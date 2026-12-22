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

#include <sstream>
#include <string>

namespace paddle {
namespace distributed {

// True when `peer` shares the same LSA rail index (`peer % lsa_size ==
// lsa_rank`) within a valid node-major communicator (`lsa_size > 0`).
inline bool IsGinRailAlignedPeer(int peer, int lsa_rank, int lsa_size) {
  return lsa_size > 0 && peer >= 0 && (peer % lsa_size) == lsa_rank;
}

// Validates that a Put() target peer satisfies the rail-only GIN constraint
// when `gin_rail_only` is enabled. Returns an empty string on success, or an
// explanatory error message on violation.
inline std::string ValidateGinPutRailTarget(
    bool gin_rail_only, int rank, int peer, int lsa_rank, int lsa_size) {
  if (!gin_rail_only || IsGinRailAlignedPeer(peer, lsa_rank, lsa_size)) {
    return "";
  }
  std::ostringstream os;
  os << "Put() with rail-only GIN (NCCL_GIN_CONNECTION_RAIL) can only target "
     << "rail-aligned peers (peer % lsa_size == lsa_rank), but rank " << rank
     << " (lsa_rank=" << lsa_rank << ", lsa_size=" << lsa_size
     << ") targeted peer " << peer;
  if (lsa_size > 0 && peer >= 0) {
    os << " (peer % lsa_size=" << (peer % lsa_size) << ")";
  }
  os << ".";
  return os.str();
}

// Validates that an IncrementPeerCounter() target peer satisfies the rail-only
// GIN constraint when `gin_rail_only` is enabled. Same-node peers
// (`lsa_index >= 0`) use LSA rather than GIN and are always allowed; inter-node
// peers (`lsa_index < 0`) must be rail-aligned. Returns an empty string on
// success, or an explanatory error message on violation.
inline std::string ValidateGinIncrementPeerCounterRailTarget(bool gin_rail_only,
                                                             int lsa_index,
                                                             int rank,
                                                             int peer,
                                                             int lsa_rank,
                                                             int lsa_size) {
  if (!gin_rail_only || lsa_index >= 0 ||
      IsGinRailAlignedPeer(peer, lsa_rank, lsa_size)) {
    return "";
  }
  std::ostringstream os;
  os << "IncrementPeerCounter() with rail-only GIN (NCCL_GIN_CONNECTION_RAIL) "
     << "can only target rail-aligned inter-node peers "
     << "(peer % lsa_size == lsa_rank), but rank " << rank
     << " (lsa_rank=" << lsa_rank << ", lsa_size=" << lsa_size
     << ") targeted peer " << peer;
  if (lsa_size > 0 && peer >= 0) {
    os << " (peer % lsa_size=" << (peer % lsa_size) << ")";
  }
  os << ".";
  return os.str();
}

// Validates group-level rail-only compatibility for GinGradCommScheduler:
// moe_sharding (expert) groups perform all-to-all Put() and credits across all
// group members, so `ranks_per_node > 1` is unsupported under rail-only GIN.
// Returns an empty string on success, or an explanatory error message on
// violation.
inline std::string ValidateGinGroupRailTopology(bool is_expert_group,
                                                int ranks_per_node,
                                                bool gin_rail_only) {
  if (!is_expert_group || ranks_per_node <= 1 || !gin_rail_only) {
    return "";
  }
  std::ostringstream os;
  os << "The moe_sharding group has ranks_per_node=" << ranks_per_node
     << " (> 1), which is unsupported under NCCL_GIN_CONNECTION_RAIL "
     << "(rail_only=true) because expert puts and credits target all ranks in "
     << "moe_sharding including non-rail peers. Ensure the moe_sharding group "
     << "has at most 1 member per node (ranks_per_node == 1) or set "
     << "PADDLE_GIN_CONNECTION_TYPE=full (or GIN_CONNECTION_TYPE=full).";
  return os.str();
}

}  // namespace distributed
}  // namespace paddle
