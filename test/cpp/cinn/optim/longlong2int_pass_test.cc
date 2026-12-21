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

TEST(LongLong2Int, SelectBranchesAreUnified) {
  ir::Var S0("S0", Int(64));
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

TEST(LongLong2Int, SharedLoopVarStaysNarrowed) {
  ir::Var S0("S0", Int(64));
  ir::Var S1("S1", Int(64));
  ir::Var i("i", Int(64));  // loop var, narrowed by the stmt pass
  ir::Var x("x", Int(64));  // nothing narrows a plain var
  ir::Var flag("flag", Bool());
  ir::Var flag2("flag2", Bool());

  Expr symbol = S0;
  Expr other_symbol = S1;
  Expr loop_var = i;
  Expr untouched = x;
  Expr condition = flag;
  Expr condition2 = flag2;

  Expr already_unified =
      ir::Select::Make(condition2,
                       ir::Min::Make(ir::Add::Make(loop_var, symbol), Expr(1)),
                       ir::Min::Make(other_symbol, Expr(1)));
  // The true branch is a dynamic index expr and gets narrowed, while the
  // false branch stays int64, so the branches have to be unified again.
  Expr mixed =
      ir::Select::Make(condition,
                       ir::Min::Make(ir::Add::Make(loop_var, symbol), Expr(1)),
                       untouched);

  ir::stmt::BlockRef body(std::vector<ir::stmt::StmtRef>{
      ir::stmt::Evaluate(already_unified), ir::stmt::Evaluate(mixed)});
  ir::stmt::For for_stmt(
      i, Expr(0), Expr(10), ir::ForType::Serial, ir::DeviceAPI::Host, body);
  ir::stmt::BlockRef block(std::vector<ir::stmt::StmtRef>{for_stmt});
  ASSERT_TRUE(TryCastLonglong2Int(block, true));

  auto result_for = block->stmts()[0].as<ir::stmt::For>();
  ASSERT_NE(result_for, nullptr);
  EXPECT_EQ(result_for->loop_var()->type(), Int(32));
  EXPECT_EQ(i->type(), Int(32));

  auto stmts = result_for->body()->stmts();
  Expr first = stmts[0].as<ir::stmt::Evaluate>()->value();
  Expr second = stmts[1].as<ir::stmt::Evaluate>()->value();
  auto first_node = first.As<ir::Select>();
  auto second_node = second.As<ir::Select>();
  ASSERT_NE(first_node, nullptr);
  ASSERT_NE(second_node, nullptr);

  EXPECT_EQ(second_node->true_value.type(), second_node->false_value.type());
  // Select::type() enforces that both branches share one type, so it aborts
  // when the shared loop var was widened after this Select was unified.
  EXPECT_NO_THROW(first.type());
  EXPECT_EQ(first_node->true_value.type(), first_node->false_value.type());
}

}  // namespace optim
}  // namespace cinn
