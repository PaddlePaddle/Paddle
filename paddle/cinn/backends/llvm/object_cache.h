// Copyright (c) 2021 CINN Authors. All Rights Reserved.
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

#include <llvm/ADT/StringMap.h>
#include <llvm/ExecutionEngine/ObjectCache.h>
#include <llvm/ExecutionEngine/Orc/IRCompileLayer.h>
#include <llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/MemoryBuffer.h>

#include <memory>

namespace cinn::backends {

class NaiveObjectCache : public llvm::ObjectCache {
 public:
  void notifyObjectCompiled(const llvm::Module *,
                            llvm::MemoryBufferRef) override;
  std::unique_ptr<llvm::MemoryBuffer> getObject(const llvm::Module *) override;

 private:
  llvm::StringMap<std::unique_ptr<llvm::MemoryBuffer>> cached_objects_;
};

llvm::Expected<std::unique_ptr<llvm::orc::IRCompileLayer::IRCompiler>>
CreateObjectCacheCompiler(llvm::orc::JITTargetMachineBuilder jtmb,
                          llvm::ObjectCache *cache);

}  // namespace cinn::backends
