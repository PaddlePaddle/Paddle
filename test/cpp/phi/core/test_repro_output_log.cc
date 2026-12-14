// Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

#include "gtest/gtest.h"
#include "paddle/phi/common/place.h"
#include "paddle/phi/core/dense_tensor.h"
#include "paddle/phi/core/device_context.h"
#include "paddle/phi/core/memory/allocation/allocator.h"
#include "paddle/phi/core/memory/allocation/vmm_placement_tag.h"
#include "paddle/phi/core/repro_output_log.h"

namespace phi {
namespace {

class RecordingGPUAllocator : public paddle::memory::allocation::Allocator {
 public:
  bool IsAllocThreadSafe() const override { return true; }
  std::vector<bool> observed_tags;

 protected:
  phi::Allocation* AllocateImpl(size_t size) override {
    observed_tags.push_back(paddle::memory::allocation::tls_prefer_evictable);
    auto* buf = new uint8_t[size > 0 ? size : 1];
    return new paddle::memory::allocation::Allocation(
        buf, size, phi::GPUPlace(0));
  }
  void FreeImpl(phi::Allocation* allocation) override {
    delete[] static_cast<uint8_t*>(allocation->ptr());
    delete allocation;
  }
};

class MockGPUDeviceContext : public phi::DeviceContext {
 public:
  explicit MockGPUDeviceContext(const phi::Allocator* alloc) {
    SetAllocator(alloc);
    SetZeroAllocator(alloc);
  }
  const Place& GetPlace() const override { return place_; }

 private:
  Place place_{phi::GPUPlace(0)};
};

}  // namespace

TEST(ReproOutputMark, TensorBaseMarkAndRegionScope) {
  phi::DenseTensor tensor;
  EXPECT_FALSE(tensor.is_reproducible_output());
  EXPECT_EQ(tensor.reproducible_output_id(), 0u);
  EXPECT_EQ(tensor.reproducible_output_slot(), 0u);

  tensor.set_reproducible_output(true);
  EXPECT_TRUE(tensor.is_reproducible_output());
  EXPECT_EQ(tensor.reproducible_output_id(), 1u);
  EXPECT_EQ(tensor.reproducible_output_slot(), 0u);

  tensor.set_reproducible_output(false);
  EXPECT_FALSE(tensor.is_reproducible_output());

  // op_id == 0 is normalized to 1 so is_reproducible_output() stays true.
  tensor.set_reproducible_output_origin(0u, 3u);
  EXPECT_TRUE(tensor.is_reproducible_output());
  EXPECT_EQ(tensor.reproducible_output_id(), 1u);
  EXPECT_EQ(tensor.reproducible_output_slot(), 3u);

  tensor.set_reproducible_output_origin(42u, 7u);
  EXPECT_TRUE(tensor.is_reproducible_output());
  EXPECT_EQ(tensor.reproducible_output_id(), 42u);
  EXPECT_EQ(tensor.reproducible_output_slot(), 7u);

  EXPECT_FALSE(phi::ReproducibleOutputRegion());
  {
    phi::ReproducibleOutputScope outer(true);
    EXPECT_TRUE(phi::ReproducibleOutputRegion());
    {
      phi::ReproducibleOutputScope inner(false);
      EXPECT_FALSE(phi::ReproducibleOutputRegion());
    }
    EXPECT_TRUE(phi::ReproducibleOutputRegion());
  }
  EXPECT_FALSE(phi::ReproducibleOutputRegion());
}

TEST(ReproOutputMark, LogAndAllowlist) {
  phi::SetReproLogEnabled(false);
  (void)phi::TakeReproAllocs();
  (void)phi::TakeReproSaved();
  phi::SetReproAllowlistEnd();

  int dummy1 = 0;
  int dummy2 = 0;
  // Disabled log ignores records.
  phi::RecordReproAlloc(10, 1, 0, &dummy1, 128);
  phi::RecordReproSaved(&dummy1);
  EXPECT_TRUE(phi::TakeReproAllocs().empty());
  EXPECT_TRUE(phi::TakeReproSaved().empty());

  // Enabled log captures non-null records and swaps out on Take*.
  phi::SetReproLogEnabled(true);
  EXPECT_TRUE(phi::ReproLogEnabled());
  phi::RecordReproAlloc(10, 1, 0, nullptr, 128);
  phi::RecordReproSaved(nullptr);
  phi::RecordReproAlloc(10, 1, 2, &dummy1, 256);
  phi::RecordReproSaved(&dummy2);
  auto allocs = phi::TakeReproAllocs();
  auto saved = phi::TakeReproSaved();
  ASSERT_EQ(allocs.size(), 1u);
  EXPECT_EQ(allocs[0].id, 10u);
  EXPECT_EQ(allocs[0].slot, 1u);
  EXPECT_EQ(allocs[0].k, 2u);
  EXPECT_EQ(allocs[0].ptr, reinterpret_cast<uint64_t>(&dummy1));
  EXPECT_EQ(allocs[0].bytes, 256u);
  ASSERT_EQ(saved.size(), 1u);
  EXPECT_EQ(saved[0].ptr, reinterpret_cast<uint64_t>(&dummy2));
  EXPECT_GT(saved[0].seq, allocs[0].seq);
  EXPECT_TRUE(phi::TakeReproAllocs().empty());
  EXPECT_TRUE(phi::TakeReproSaved().empty());
  phi::SetReproLogEnabled(false);

  // Legacy mode (allowlist inactive): always true with k=0.
  EXPECT_EQ(phi::ShouldPlaceReproEvictable(5, 0), std::make_pair(true, 0u));

  // Active empty allowlist: always false, incrementing k per (op_id, slot).
  phi::SetReproAllowlistBegin({});
  EXPECT_EQ(phi::ShouldPlaceReproEvictable(5, 0), std::make_pair(false, 0u));
  EXPECT_EQ(phi::ShouldPlaceReproEvictable(5, 0), std::make_pair(false, 1u));

  // Active populated allowlist: matches exact (op_id, slot, k).
  phi::SetReproAllowlistBegin({std::make_tuple(5u, 0u, 1u)});
  EXPECT_EQ(phi::ShouldPlaceReproEvictable(5, 0), std::make_pair(false, 0u));
  EXPECT_EQ(phi::ShouldPlaceReproEvictable(5, 0), std::make_pair(true, 1u));
  EXPECT_EQ(phi::ShouldPlaceReproEvictable(5, 0), std::make_pair(false, 2u));
  phi::SetReproAllowlistEnd();
}

TEST(ReproOutputMark, DeviceContextAllocRoutingAndLogging) {
  auto alloc = std::make_shared<RecordingGPUAllocator>();
  MockGPUDeviceContext ctx(alloc.get());
  phi::SetReproAllowlistEnd();
  phi::SetReproLogEnabled(true);
  (void)phi::TakeReproAllocs();

  // 1. Unmarked tensor: tag remains false, nothing logged.
  phi::DenseTensor unmarked;
  unmarked.Resize({16});
  void* p_unmarked = ctx.Alloc(&unmarked, DataType::FLOAT32);
  ASSERT_NE(p_unmarked, nullptr);
  ASSERT_EQ(alloc->observed_tags.size(), 1u);
  EXPECT_FALSE(alloc->observed_tags.back());
  EXPECT_FALSE(paddle::memory::allocation::tls_prefer_evictable);
  EXPECT_TRUE(phi::TakeReproAllocs().empty());

  // 2. Marked tensor in legacy mode: tag set to true during alloc, restored
  // afterwards, and allocation is recorded.
  phi::DenseTensor marked;
  marked.Resize({16});
  marked.set_reproducible_output_origin(7u, 2u);
  void* p_marked = ctx.Alloc(&marked, DataType::FLOAT32);
  ASSERT_NE(p_marked, nullptr);
  ASSERT_EQ(alloc->observed_tags.size(), 2u);
  EXPECT_TRUE(alloc->observed_tags.back());
  EXPECT_FALSE(paddle::memory::allocation::tls_prefer_evictable);
  auto recs = phi::TakeReproAllocs();
  ASSERT_EQ(recs.size(), 1u);
  EXPECT_EQ(recs[0].id, 7u);
  EXPECT_EQ(recs[0].slot, 2u);
  EXPECT_EQ(recs[0].k, 0u);
  EXPECT_EQ(recs[0].ptr, reinterpret_cast<uint64_t>(p_marked));
  EXPECT_EQ(recs[0].bytes, 16u * sizeof(float));

  // 3. Re-allocating the same already-sufficient tensor skips repro marking
  // and does not emit a duplicate log record.
  void* p_reused = ctx.Alloc(&marked, DataType::FLOAT32);
  EXPECT_EQ(p_reused, p_marked);
  EXPECT_EQ(alloc->observed_tags.size(), 2u);
  EXPECT_TRUE(phi::TakeReproAllocs().empty());

  // 4. Allowlist mode: only matching occurrence k gets evictable tag, while
  // both occurrences are logged with their canonical k.
  phi::SetReproAllowlistBegin({std::make_tuple(9u, 1u, 1u)});
  phi::DenseTensor t0, t1;
  t0.Resize({8});
  t1.Resize({8});
  t0.set_reproducible_output_origin(9u, 1u);
  t1.set_reproducible_output_origin(9u, 1u);
  void* p0 = ctx.Alloc(&t0, DataType::FLOAT32);
  void* p1 = ctx.Alloc(&t1, DataType::FLOAT32);
  ASSERT_NE(p0, nullptr);
  ASSERT_NE(p1, nullptr);
  ASSERT_EQ(alloc->observed_tags.size(), 4u);
  EXPECT_FALSE(alloc->observed_tags[2]);  // k=0 not in allowlist
  EXPECT_TRUE(alloc->observed_tags[3]);   // k=1 in allowlist
  recs = phi::TakeReproAllocs();
  ASSERT_EQ(recs.size(), 2u);
  EXPECT_EQ(recs[0].k, 0u);
  EXPECT_EQ(recs[1].k, 1u);

  phi::SetReproAllowlistEnd();
  phi::SetReproLogEnabled(false);
}

}  // namespace phi
