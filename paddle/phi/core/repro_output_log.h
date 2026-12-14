// Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License,
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <atomic>
#include <cstdint>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// Observation only: who allocated what, and what the backward graph kept.
//
// The question this answers is "does this allocation end up saved for
// backward". Neither half is knowable on its own -- whether a buffer is kept
// depends on which op consumes it, and that op is not known where the buffer
// is allocated. So record both halves and join them offline by address:
//
//   * every op output allocation is recorded with (op id, slot, ptr, bytes)
//     in DeviceContext::Impl::Alloc, and
//   * every tensor the backward graph keeps is recorded by address in
//     egr::TensorWrapper's constructor.
//
// Joining the two gives (op, slot) -> kept, which is a property of the graph,
// not of a step. Off by default; a thread-local flag keeps the hot paths at
// one predictable branch when it is off.
namespace phi {

struct ReproAllocRecord {
  uint64_t id;
  uint64_t slot;
  uint64_t k;
  uint64_t ptr;
  uint64_t bytes;
  uint64_t seq;
};

struct ReproSavedRecord {
  uint64_t ptr;
  uint64_t seq;
};

inline bool& ReproLogEnabledRef() {
  static thread_local bool enabled = false;
  return enabled;
}

inline void SetReproLogEnabled(bool on) { ReproLogEnabledRef() = on; }
inline bool ReproLogEnabled() { return ReproLogEnabledRef(); }

inline std::vector<ReproAllocRecord>& ReproAllocLogRef() {
  static thread_local std::vector<ReproAllocRecord> log;
  return log;
}

inline std::vector<ReproSavedRecord>& ReproSavedLogRef() {
  static thread_local std::vector<ReproSavedRecord> log;
  return log;
}

inline std::atomic<uint64_t>& ReproSeqCounterRef() {
  static std::atomic<uint64_t> counter{0};
  return counter;
}

inline uint64_t GetNextReproSeq() { return ++ReproSeqCounterRef(); }

inline void RecordReproAlloc(
    uint32_t id, uint32_t slot, uint32_t k, const void* ptr, size_t bytes) {
  if (!ReproLogEnabled() || ptr == nullptr) return;
  ReproAllocLogRef().push_back(ReproAllocRecord{
      id, slot, k, reinterpret_cast<uint64_t>(ptr), bytes, GetNextReproSeq()});
}

inline void RecordReproSaved(const void* ptr) {
  if (!ReproLogEnabled() || ptr == nullptr) return;
  ReproSavedLogRef().push_back(
      ReproSavedRecord{reinterpret_cast<uint64_t>(ptr), GetNextReproSeq()});
}

// Hand the recorded batch to the caller and start a new one. Both are
// per-thread; the caller is expected to be the one thread that ran the pass.
inline std::vector<ReproAllocRecord> TakeReproAllocs() {
  auto& log = ReproAllocLogRef();
  std::vector<ReproAllocRecord> out;
  out.swap(log);
  return out;
}

inline std::vector<ReproSavedRecord> TakeReproSaved() {
  auto& log = ReproSavedLogRef();
  std::vector<ReproSavedRecord> out;
  out.swap(log);
  return out;
}

// Per-region structural allowlist for exact `mark` placement:
// keys are (op_id, slot, occurrence_k) within the current region.
// Evaluated at DeviceContext::Impl::Alloc (exact same site as
// RecordReproAlloc), so view/0-size/CPU tensors never perturb occurrence
// counts.
struct ReproAllowlistState {
  bool active{false};
  std::unordered_set<uint64_t> allow;
  std::unordered_map<uint64_t, uint32_t> occ;
};

inline ReproAllowlistState& ReproAllowlistRef() {
  static thread_local ReproAllowlistState state;
  return state;
}

inline uint64_t EncodeReproKey(uint32_t op_id, uint32_t slot, uint32_t k) {
  return (static_cast<uint64_t>(op_id & 0xFFFFFFu) << 40) |
         (static_cast<uint64_t>(slot & 0xFFu) << 32) | static_cast<uint64_t>(k);
}

inline void SetReproAllowlistBegin(
    const std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>& keys) {
  auto& s = ReproAllowlistRef();
  s.allow.clear();
  s.occ.clear();
  s.allow.reserve(keys.size() * 2 + 8);
  for (const auto& t : keys) {
    s.allow.insert(
        EncodeReproKey(std::get<0>(t), std::get<1>(t), std::get<2>(t)));
  }
  s.active = true;
}

inline void SetReproAllowlistEnd() {
  auto& s = ReproAllowlistRef();
  s.active = false;
  s.allow.clear();
  s.occ.clear();
}

// Called once per GPU allocation of a marked op output in DeviceContext::Alloc.
// Returns {should_place_evictable, occurrence_k} using the single canonical
// counter so learning (RecordReproAlloc) and lookup can never drift apart.
inline std::pair<bool, uint32_t> ShouldPlaceReproEvictable(uint32_t op_id,
                                                           uint32_t slot) {
  auto& s = ReproAllowlistRef();
  if (!s.active) return {true, 0u};  // legacy full-region mark mode
  const uint64_t pair_key =
      (static_cast<uint64_t>(op_id & 0xFFFFFFu) << 8) | (slot & 0xFFu);
  const uint32_t k = s.occ[pair_key]++;
  if (s.allow.empty()) return {false, k};
  return {s.allow.count(EncodeReproKey(op_id, slot, k)) != 0, k};
}

}  // namespace phi
