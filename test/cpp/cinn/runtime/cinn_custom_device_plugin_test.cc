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
//
// Tests for CinnCustomDevicePlugin::GetInstance
//   1. Concurrent reads after initialisation must return the same object.
//   2. Concurrent first insertion into the empty map must yield one
//      singleton (the exact crash site of the unfixed data race).
//   3. Different device_types must produce distinct, isolated instances.
//
// Gating note: CinnCustomDevicePlugin (cinn header) requires
// CINN_WITH_CUSTOM_DEVICE, while phi's LoadCustomRuntimeLib requires
// PADDLE_WITH_CUSTOM_DEVICE; both are defined when the build enables
// WITH_CUSTOM_DEVICE, so the file requires both.

#if defined(CINN_WITH_CUSTOM_DEVICE) && defined(PADDLE_WITH_CUSTOM_DEVICE)

#include <atomic>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "paddle/cinn/runtime/custom_device/custom_device_backend_api.h"
#include "paddle/phi/backends/custom/fake_cpu_device.h"
#include "paddle/phi/backends/device_ext.h"
#include "paddle/phi/backends/device_manager.h"

namespace {

using Plugin = cinn::runtime::custom_device::CinnCustomDevicePlugin;

// ---------------------------------------------------------------------------
// Minimal C_CinnInterface stub — only the two compiler hooks used by
// DefaultCompilerToolchain need to be non-null.
// ---------------------------------------------------------------------------
C_Status StubCompile(void* /*dev_ptr*/,
                     const char* /*code*/,
                     char* /*out_path*/,
                     size_t /*len*/) {
  return C_SUCCESS;
}

const char* StubGetRuntimeSource(void* /*dev_ptr*/) { return ""; }

C_CinnInterface MakeStubCinnInterface() {
  C_CinnInterface cif;
  std::memset(&cif, 0, sizeof(cif));
  cif.size = sizeof(C_CinnInterface);
  cif.dev_ptr = nullptr;
  cif.compile = StubCompile;
  cif.get_runtime_source = StubGetRuntimeSource;
  return cif;
}

// ---------------------------------------------------------------------------
// Register a fake custom device that exposes our stub C_CinnInterface.
// Piggybacks on fake_cpu_device.h for all device callbacks; only overrides
// cinn_interface. Both iface and cif are heap-allocated and intentionally
// leaked (they must outlive the test process).
// ---------------------------------------------------------------------------
void RegisterFakeDeviceWithCinn(const char* device_type) {
  CustomRuntimeParams params;
  params.size = sizeof(CustomRuntimeParams);
  auto iface = std::make_unique<C_DeviceInterface>();
  params.interface = iface.get();
  InitFakeCPUDevice(&params);
  params.device_type = const_cast<char*>(device_type);

  auto* cif = new C_CinnInterface(MakeStubCinnInterface());
  params.interface->cinn_interface = cif;

  phi::LoadCustomRuntimeLib(params, std::move(iface), "", nullptr);
}

// ---------------------------------------------------------------------------
// Spawn `nthreads` threads that all call GetInstance(place) simultaneously
// (spin-wait start barrier) and return the collected instance addresses.
// ---------------------------------------------------------------------------
std::vector<Plugin*> RunConcurrentGetInstance(const phi::Place& place,
                                              int nthreads) {
  std::vector<Plugin*> results(nthreads, nullptr);
  std::vector<std::thread> threads;
  threads.reserve(nthreads);

  std::atomic<bool> go{false};
  for (int i = 0; i < nthreads; ++i) {
    threads.emplace_back([&, i]() {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      results[i] = &Plugin::GetInstance(place);
    });
  }
  go.store(true, std::memory_order_release);
  for (auto& t : threads) t.join();
  return results;
}

static const char* kDeviceTypeA = "FakeCinnDeviceA";
static const char* kDeviceTypeB = "FakeCinnDeviceB";

class CinnPluginTest : public ::testing::Test {
 protected:
  // The bundled googletest is 1.9.0, which predates SetUpTestSuite (added in
  // 1.10); SetUpTestCase is the hook actually invoked for this version.
  static void SetUpTestCase() {
    RegisterFakeDeviceWithCinn(kDeviceTypeA);
    RegisterFakeDeviceWithCinn(kDeviceTypeB);
  }
};

}  // namespace

// ---------------------------------------------------------------------------
// Test 1: concurrent GetInstance calls on an ALREADY-INITIALISED device type
// (the read-only fast path) must all return the same object address, and the
// published instance's observable state (toolchain pointer) must be fully
// constructed by the time the priming call returns.
// ---------------------------------------------------------------------------
TEST_F(CinnPluginTest, ConcurrentSameDeviceReturnsSingleton) {
  phi::Place place(phi::AllocationType::CUSTOM, 0, kDeviceTypeA);
  Plugin& canonical = Plugin::GetInstance(place);  // prime the singleton
  ASSERT_NE(canonical.GetToolchain(), nullptr);
  auto* canonical_toolchain = canonical.GetToolchain();

  auto results = RunConcurrentGetInstance(place, /*nthreads=*/32);
  for (size_t i = 0; i < results.size(); ++i) {
    EXPECT_EQ(results[i], &canonical)
        << "Thread " << i << " got a different Plugin instance";
    // Every concurrently-observed instance must expose the same, already
    // initialised toolchain (no partially-constructed publication).
    EXPECT_EQ(results[i]->GetToolchain(), canonical_toolchain);
  }
}

// ---------------------------------------------------------------------------
// Test 2: threads race to perform the very FIRST insertion into the empty
// map — this is the exact crash site of the unfixed data race.
//
// Uniqueness guarantee: a fresh device_type name is generated per test run
// using an atomic counter, ensuring the function-local static map has no
// prior entry for this type regardless of --gtest_repeat or test ordering.
// ---------------------------------------------------------------------------
TEST_F(CinnPluginTest, ParallelFirstAccessReturnsSingleton) {
  static std::atomic<int> counter{0};
  int idx = counter.fetch_add(1, std::memory_order_relaxed);
  std::string fresh_type = "FakeCinnDeviceFirstAccess_" + std::to_string(idx);
  RegisterFakeDeviceWithCinn(fresh_type.c_str());
  phi::Place place(phi::AllocationType::CUSTOM, 0, fresh_type);

  auto results = RunConcurrentGetInstance(place, /*nthreads=*/32);

  // GetInstance returns a reference, so no thread can record a null pointer;
  // the only thing worth asserting is that all threads observed one instance.
  Plugin* expected = results[0];
  for (size_t i = 0; i < results.size(); ++i) {
    EXPECT_EQ(results[i], expected)
        << "Thread " << i << " received a different instance (data race)";
  }
}

// ---------------------------------------------------------------------------
// Test 3: two different device_types must yield distinct, isolated
// instances, each with a valid (non-null) toolchain.
// ---------------------------------------------------------------------------
TEST_F(CinnPluginTest, DifferentDeviceTypesAreIsolated) {
  phi::Place placeA(phi::AllocationType::CUSTOM, 0, kDeviceTypeA);
  phi::Place placeB(phi::AllocationType::CUSTOM, 0, kDeviceTypeB);

  Plugin& pluginA = Plugin::GetInstance(placeA);
  Plugin& pluginB = Plugin::GetInstance(placeB);

  EXPECT_NE(&pluginA, &pluginB)
      << "Two different device_types must not share a Plugin instance";
  EXPECT_NE(pluginA.GetToolchain(), nullptr);
  EXPECT_NE(pluginB.GetToolchain(), nullptr);
  EXPECT_NE(pluginA.GetToolchain(), pluginB.GetToolchain());
}

#endif  // CINN_WITH_CUSTOM_DEVICE && PADDLE_WITH_CUSTOM_DEVICE
