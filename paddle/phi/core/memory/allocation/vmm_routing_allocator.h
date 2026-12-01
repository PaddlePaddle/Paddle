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

#pragma once

namespace paddle {
namespace memory {
namespace allocation {

// Thread-local placement hint. When true, allocations on the calling thread
// prefer the high (evictable) end of the shared large-pool VA reservation. It
// is flipped only for the duration of an explicit `vmm_evictable()` scope;
// because `paddle.empty` completes the allocation synchronously on the calling
// thread, a thread-local flag is sufficient (no cross-stream propagation).
//
// The tag only affects where a *new* mapping is created when no suitable free
// block exists; it does not create a separate pool. Free does not read this
// tag: freed blocks always return to the shared large-pool free list and may be
// reused by either stable or evictable requests.
inline thread_local bool tls_prefer_evictable = false;

// RAII toggle for tls_prefer_evictable. Exception-safe: restores the previous
// value on scope exit.
struct EvictableScopeGuard {
  bool prev_;
  EvictableScopeGuard() : prev_(tls_prefer_evictable) {
    tls_prefer_evictable = true;
  }
  ~EvictableScopeGuard() { tls_prefer_evictable = prev_; }
  EvictableScopeGuard(const EvictableScopeGuard&) = delete;
  EvictableScopeGuard& operator=(const EvictableScopeGuard&) = delete;
};

// Python-facing context manager. Flips tls_prefer_evictable to true on
// __enter__ and restores the previous value on __exit__. A fresh instance is
// returned by each `paddle.base.core.vmm_evictable()` call, so nesting works.
// `vmm_evictable(False)` sets the tag to false instead, so code called inside
// an evictable scope can allocate stable (e.g. caches that outlive it).
class VmmEvictableScope {
 public:
  explicit VmmEvictableScope(bool enable = true) : enable_(enable) {}
  void Enter() {
    prev_ = tls_prefer_evictable;
    tls_prefer_evictable = enable_;
  }
  void Exit() { tls_prefer_evictable = prev_; }

 private:
  bool enable_{true};
  bool prev_{false};
};

}  // namespace allocation
}  // namespace memory
}  // namespace paddle
