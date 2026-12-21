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

#include <gtest/gtest.h>

#include <vector>

#include "paddle/cinn/ir/ir.h"
#include "paddle/cinn/ir/stmt.h"
#include "paddle/cinn/optim/longlong2int_pass.h"

namespace cinn {
namespace optim {

// The pass narrows index exprs from int64 to int32 in place. When only one
// side of a Select (or of a Min/Max) is narrowed, the node is left with
// branches of different types, and Select::type() then aborts with
// "Type of Select must be same". The pass has to unify the types again.

TEST(LongLong2Int, SelectBranchesAreUnified) {
  // A var whose name starts with `S` is a symbol, so the Min below is a
  // dynamic index expr and gets narrowed to int32 by the pass.
  ir::Var S0("S0", Int(64));
  // Nothing narrows a plain var, so this branch stays int64.
  ir::Var x("x", Int(64));
  ir::Var flag("flag", Bool());

  Expr symbol = S0;
  Expr untouched = x;
  Expr condition = flag;

  Expr narrowed_branch = ir::Min::Make(symbol, Expr(1));
  Expr select = ir::Select::Make(condition, narrowed_branch, untouched);

  ir::stmt::BlockRef block(
      std::vector<ir::stmt::StmtRef>{ir::stmt::Evaluate(select)});
  ASSERT_TRUE(TryCastLonglong2Int(block, true));

  Expr result = block->stmts()[0].as<ir::stmt::Evaluate>()->value();
  auto node = result.As<ir::Select>();
  ASSERT_NE(node, nullptr);
  EXPECT_EQ(node->true_value.type(), node->false_value.type());
  // Select::type() enforces that both branches share one type, it aborts
  // when the pass leaves them with different types.
  EXPECT_EQ(result.type(), node->true_value.type());
}

TEST(LongLong2Int, MinOperandsAreUnified) {
  ir::Var S0("S0", Int(64));
  ir::Var f("f", Float(32));

  Expr symbol = S0;
  Expr float_var = f;

  // Narrowed to int32 by the pass.
  Expr narrowed = ir::Min::Make(symbol, Expr(1));
  // A cast of a float is not an index expr, so the outer Min is not treated
  // as an index expr and the pass only recurses into its operands.
  Expr untouched = ir::Cast::Make(Int(64), float_var);
  Expr outer = ir::Min::Make(narrowed, untouched);

  ir::stmt::BlockRef block(
      std::vector<ir::stmt::StmtRef>{ir::stmt::Evaluate(outer)});
  ASSERT_TRUE(TryCastLonglong2Int(block, true));

  Expr result = block->stmts()[0].as<ir::stmt::Evaluate>()->value();
  auto node = result.As<ir::Min>();
  ASSERT_NE(node, nullptr);
  EXPECT_EQ(node->a().type(), node->b().type());
  EXPECT_EQ(result.type(), node->a().type());
}

TEST(LongLong2Int, MaxOperandsAreUnified) {
  ir::Var S0("S0", Int(64));
  ir::Var f("f", Float(32));

  Expr symbol = S0;
  Expr float_var = f;

  Expr narrowed = ir::Max::Make(symbol, Expr(1));
  Expr untouched = ir::Cast::Make(Int(64), float_var);
  Expr outer = ir::Max::Make(narrowed, untouched);

  ir::stmt::BlockRef block(
      std::vector<ir::stmt::StmtRef>{ir::stmt::Evaluate(outer)});
  ASSERT_TRUE(TryCastLonglong2Int(block, true));

  Expr result = block->stmts()[0].as<ir::stmt::Evaluate>()->value();
  auto node = result.As<ir::Max>();
  ASSERT_NE(node, nullptr);
  EXPECT_EQ(node->a().type(), node->b().type());
  EXPECT_EQ(result.type(), node->a().type());
}

}  // namespace optim
}  // namespace cinn
