// Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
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

#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "paddle/common/macros.h"
#include "paddle/phi/common/place.h"
#include "paddle/phi/core/distributed/comm_context.h"

#if defined(PADDLE_WITH_NCCL) || defined(PADDLE_WITH_RCCL)
#include "paddle/phi/backends/gpu/forwards.h"
#include "paddle/phi/core/distributed/nccl_config.h"
#endif

#if defined(PADDLE_WITH_FLAGCX)
#include <flagcx.h>
#endif

namespace phi {
namespace distributed {

struct P2POption {
  bool is_p2p_op;
  int p2p_rank;
  int num_ranks;
  int rank;
};

class Store;

class CommContextManager {
 public:
  CommContextManager() = default;
  ~CommContextManager() = default;

  static CommContextManager& GetInstance() {
    static CommContextManager instance;
    return instance;
  }

  void SetStore(const std::shared_ptr<Store>& store) { store_ = store; }

  CommContext* Emplace(const std::string& unique_comm_key,
                       std::unique_ptr<CommContext> comm_context);

  PADDLE_API CommContext* Get(const std::string& unique_comm_key) const;

  PADDLE_API void Erase(const std::string& unique_comm_key);

#if defined(PADDLE_WITH_NCCL) || defined(PADDLE_WITH_RCCL)
  int GetRingId(const ncclComm_t& comm) const;
#endif

  PADDLE_API bool Has(const std::string& unique_comm_key) const;

  PADDLE_API static void SetDeviceId(int dev_id);

  PADDLE_API void SetGroupSize(const std::string& pg_key, int size);

  PADDLE_API void AddGroupRanks(const std::string& pg_key,
                                std::vector<int> global_ranks);

  PADDLE_API std::vector<int> GetGroupRanks(const std::string& pg_key) const;

#if defined(PADDLE_WITH_NCCL) || defined(PADDLE_WITH_RCCL)
  static void CreateNCCLCommContext(
      const std::shared_ptr<Store>& store,
      const std::string& unique_comm_key,
      int rank,
      int size,
      const std::string& hash_key = "",
      const P2POption* opt = nullptr,
      int nccl_comm_init_option = 0,
      std::shared_ptr<phi::distributed::NCCLConfig> nccl_config_ptr = nullptr);
  static void RecreateNCCLComm(const std::shared_ptr<Store>& store,
                               const std::string& unique_comm_key,
                               int rank,
                               const std::string& hash_key = "",
                               const P2POption* opt = nullptr);
  PADDLE_API static void CreateNCCLCommContextFromComm(
      const std::string& unique_comm_key,
      int rank,
      int size,
      ncclComm_t nccl_comm,
      int device_id = -1);
#endif

#if defined(PADDLE_WITH_GLOO)
  static void CreateGlooCommContext(const std::shared_ptr<Store>& store,
                                    const std::string& unique_comm_key,
                                    int rank,
                                    int size);
#endif

#ifdef PADDLE_WITH_CUSTOM_DEVICE
  static void CreateXCCLCommContext(const std::shared_ptr<Store>& store,
                                    const std::string& unique_comm_key,
                                    const Place& place,
                                    int rank,
                                    int size,
                                    const std::string& hash_key = "");
#endif

#if defined(PADDLE_WITH_XPU_BKCL)
  static void CreateBKCLCommContext(const std::shared_ptr<Store>& store,
                                    const std::string& unique_comm_key,
                                    int rank,
                                    int size,
                                    const std::string& hash_key = "");
#endif

#if defined(PADDLE_WITH_FLAGCX)
  static void CreateFlagcxCommContext(const std::shared_ptr<Store>& store,
                                      const std::string& unique_comm_key,
                                      int rank,
                                      int size,
                                      const std::string& hash_key = "");
#endif

 private:
  DISABLE_COPY_AND_ASSIGN(CommContextManager);

  std::unordered_map<std::string, std::unique_ptr<CommContext>>
      id_to_comm_context_;
  std::shared_ptr<Store> store_;
  static int device_id;

  // process group key to global ranks map
  std::unordered_map<std::string, std::vector<int>> pg_key_ranks_;
  // process group key to group size map
  std::unordered_map<std::string, int> pg_key_size_;
};

}  // namespace distributed
}  // namespace phi
