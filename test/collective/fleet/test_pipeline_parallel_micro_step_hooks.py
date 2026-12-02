# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest
from contextlib import ExitStack
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

from paddle import nn
from paddle.distributed.fleet import DistributedStrategy
from paddle.distributed.fleet.meta_parallel import (
    pipeline_event_hook as pp_ev,
    pipeline_parallel as pp_mod,
)
from paddle.distributed.fleet.meta_parallel.pipeline_parallel import (
    PipelineParallelMicroStepCallback,
    PipelineParallelMicroStepLocations,
    _raise_p2p_issued_and_wait,
    register_global_pipeline_parallel_hook,
)
from paddle.distributed.fleet.meta_parallel.pp_utils import (
    p2p_communication as p2p_mod,
)
from paddle.distributed.fleet.meta_parallel.pp_utils.p2p_communication import (
    P2pHelper,
)

PLACEHOLDER = "placeholder"


class TestMicroStepLocations(unittest.TestCase):
    def test_p2p_issued_enum_member(self):
        self.assertEqual(
            PipelineParallelMicroStepLocations.P2P_ISSUED.value, 'p2p_issued'
        )
        self.assertIs(
            PipelineParallelMicroStepLocations('p2p_issued'),
            PipelineParallelMicroStepLocations.P2P_ISSUED,
        )

    def test_registry_contains_all_locations(self):
        callbacks = PipelineParallelMicroStepCallback()
        self.assertEqual(
            set(callbacks.hooks.keys()),
            set(PipelineParallelMicroStepLocations),
        )
        self.assertEqual(
            callbacks.hooks[PipelineParallelMicroStepLocations.P2P_ISSUED], []
        )

    def test_register_and_fire(self):
        callbacks = PipelineParallelMicroStepCallback()
        calls = []

        callbacks.register_hook(
            PipelineParallelMicroStepLocations.P2P_ISSUED,
            lambda **kw: calls.append(('first', kw)),
        )
        callbacks.register_hook(
            PipelineParallelMicroStepLocations.P2P_ISSUED,
            lambda **kw: calls.append(('second', kw)),
        )
        # a hook on another location must not be triggered by P2P_ISSUED
        callbacks.register_hook(
            PipelineParallelMicroStepLocations.FORWARD_END,
            lambda **kw: calls.append(('forward_end', kw)),
        )

        callbacks.on_location(
            PipelineParallelMicroStepLocations.P2P_ISSUED,
            output_tensor=PLACEHOLDER,
            step_id=7,
        )

        # hooks run in registration order, and only for this location
        self.assertEqual([name for name, _ in calls], ['first', 'second'])
        for _, kwargs in calls:
            self.assertEqual(
                kwargs, {'output_tensor': PLACEHOLDER, 'step_id': 7}
            )

    def test_no_hook_registered_is_noop(self):
        callbacks = PipelineParallelMicroStepCallback()
        callbacks.on_location(
            PipelineParallelMicroStepLocations.P2P_ISSUED,
            output_tensor=None,
            step_id=0,
        )

    def test_invalid_location_message_lists_p2p_issued(self):
        callbacks = PipelineParallelMicroStepCallback()
        with self.assertRaises(AssertionError) as ctx:
            callbacks.register_hook('not_a_location', lambda **kw: None)
        self.assertIn('p2p_issued', str(ctx.exception))

        with self.assertRaises(AssertionError) as ctx:
            callbacks.on_location('not_a_location')
        self.assertIn('p2p_issued', str(ctx.exception))

    def test_global_registration(self):
        location = PipelineParallelMicroStepLocations.P2P_ISSUED
        global_hooks = pp_mod.pipeline_parallel_callbacks_.hooks[location]
        before = len(global_hooks)
        fired = []
        try:
            register_global_pipeline_parallel_hook(
                location, lambda **kw: fired.append(kw)
            )
            self.assertEqual(len(global_hooks), before + 1)
            pp_mod.pipeline_parallel_callbacks_.on_location(
                location, output_tensor=None, step_id=3
            )
            self.assertEqual(fired, [{'output_tensor': None, 'step_id': 3}])
        finally:
            del global_hooks[before:]
        self.assertEqual(len(global_hooks), before)


class _FakeReq:
    def __init__(self, log, name):
        self._log = log
        self._name = name

    def wait(self):
        self._log.append(self._name)


class TestSendForwardOverlapP2pComm(unittest.TestCase):
    """`P2pHelper.send_forward` must be able to defer its wait handles.

    The `P2P_ISSUED` hook is only useful if the send can be issued without
    being waited on inline, so `overlap_p2p_comm=True` has to forward
    `wait_on_reqs=False` to `_p2p_helper` and hand the handles back to the
    caller instead of consuming them.
    """

    def setUp(self):
        self.calls = []
        self.waited = []
        self.handles = [_FakeReq(self.waited, 'req0')]

        def fake_p2p_helper(**kwargs):
            self.calls.append(kwargs)
            reqs = None if kwargs['wait_on_reqs'] else self.handles
            return None, None, reqs

        self._orig = p2p_mod._p2p_helper
        p2p_mod._p2p_helper = fake_p2p_helper

        self.helper = P2pHelper(use_cache=True, dynamic_shape=False)
        # `_send_meta` talks to the pipeline process group, which is out of
        # scope here: this test only pins down the wait-handle plumbing.
        self.meta_sent = []
        self.helper._send_meta = lambda *args, **kwargs: self.meta_sent.append(
            (args, kwargs)
        )

    def tearDown(self):
        p2p_mod._p2p_helper = self._orig

    def test_default_waits_inline_and_returns_none(self):
        ret = self.helper.send_forward(
            PLACEHOLDER, pp_last_stage=False, batch_p2p_comm=False
        )
        self.assertIsNone(ret)
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(self.calls[0]['wait_on_reqs'])
        self.assertIs(self.calls[0]['tensor_send_next'], PLACEHOLDER)
        self.assertFalse(self.calls[0]['batch_p2p_comm'])
        self.assertEqual(len(self.meta_sent), 1)
        self.assertEqual(self.waited, [])

    def test_overlap_returns_handles_without_waiting(self):
        handles = self.helper.send_forward(
            PLACEHOLDER,
            pp_last_stage=False,
            batch_p2p_comm=False,
            overlap_p2p_comm=True,
        )
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(self.calls[0]['wait_on_reqs'])
        # nothing has been waited on yet: that is the caller's job, after the
        # P2P_ISSUED hook has enqueued its kernels.
        self.assertEqual(self.waited, [])
        self.assertIs(handles, self.handles)
        for handle in handles:
            handle.wait()
        self.assertEqual(self.waited, ['req0'])

    def test_batch_p2p_comm_yields_no_handles(self):
        # `_batched_p2p_ops` runs on the calculation stream, so `_p2p_helper`
        # returns no requests and `send_forward` must degrade gracefully.
        def fake_p2p_helper(**kwargs):
            self.calls.append(kwargs)
            return None, None, None

        p2p_mod._p2p_helper = fake_p2p_helper
        handles = self.helper.send_forward(
            PLACEHOLDER,
            pp_last_stage=False,
            batch_p2p_comm=True,
            overlap_p2p_comm=True,
        )
        self.assertIsNone(handles)
        self.assertTrue(self.calls[0]['batch_p2p_comm'])

    def test_last_stage_sends_nothing(self):
        for overlap in (False, True):
            handles = self.helper.send_forward(
                PLACEHOLDER,
                pp_last_stage=True,
                batch_p2p_comm=False,
                overlap_p2p_comm=overlap,
            )
            self.assertIsNone(handles)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.meta_sent, [])

    def test_skip_check_meta_is_forwarded(self):
        self.helper.send_forward(
            PLACEHOLDER,
            pp_last_stage=False,
            batch_p2p_comm=False,
            skip_check_meta=True,
            overlap_p2p_comm=True,
        )
        self.assertEqual(self.meta_sent[0][1].get('skip_check_meta'), True)


class TestRaiseP2pIssuedAndWait(unittest.TestCase):
    """The hook must run *before* the deferred wait handles are consumed.

    This is the whole point of the location: if the wait happened first the
    hook's kernels could no longer overlap the send/recv.
    """

    def setUp(self):
        self.log = []
        self.callbacks = PipelineParallelMicroStepCallback()
        self.callbacks.register_hook(
            PipelineParallelMicroStepLocations.P2P_ISSUED,
            lambda **kw: self.log.append(('hook', kw)),
        )

    def test_hook_runs_before_every_wait(self):
        handles = [_FakeReq(self.log, 'req0'), _FakeReq(self.log, 'req1')]
        _raise_p2p_issued_and_wait(
            self.callbacks, handles, PLACEHOLDER, step_id=5
        )
        self.assertEqual(
            self.log,
            [
                ('hook', {'output_tensor': PLACEHOLDER, 'step_id': 5}),
                'req0',
                'req1',
            ],
        )

    def test_no_handles_still_raises_the_location(self):
        # the batch_p2p_comm=True path: communication already ran on the
        # calculation stream, so `_p2p_helper` returns no requests
        _raise_p2p_issued_and_wait(self.callbacks, None, PLACEHOLDER, step_id=0)
        self.assertEqual(
            self.log, [('hook', {'output_tensor': PLACEHOLDER, 'step_id': 0})]
        )

    def test_empty_handle_list(self):
        _raise_p2p_issued_and_wait(self.callbacks, [], None, step_id=1)
        self.assertEqual(
            self.log, [('hook', {'output_tensor': None, 'step_id': 1})]
        )

    def test_without_hooks_only_waits(self):
        callbacks = PipelineParallelMicroStepCallback()
        handles = [_FakeReq(self.log, 'req0')]
        _raise_p2p_issued_and_wait(callbacks, handles, PLACEHOLDER, step_id=2)
        self.assertEqual(self.log, ['req0'])


class TestPipelineEventHook(unittest.TestCase):
    def setUp(self):
        self.hook = pp_ev.PipelineEventHook()
        self.events = []
        self.handle = self.hook.register(
            lambda event, payload: self.events.append((event, payload))
        )

    def test_forward_span_payload(self):
        with self.hook.forward(micro=3, chunk=1):
            self.assertEqual(
                self.events, [(pp_ev.FORWARD_BEGIN, {'micro': 3, 'chunk': 1})]
            )
        self.assertEqual(
            self.events,
            [
                (pp_ev.FORWARD_BEGIN, {'micro': 3, 'chunk': 1}),
                (pp_ev.FORWARD_END, {'micro': 3, 'chunk': 1}),
            ],
        )

    def test_nested_spans_close_on_error(self):
        with (
            self.assertRaisesRegex(RuntimeError, 'test failure'),
            self.hook.step(),
            self.hook.phase('cooldown', micro=7),
        ):
            raise RuntimeError('test failure')
        payload = {'phase': 'cooldown', 'micro': 7}
        self.assertEqual(
            self.events,
            [
                (pp_ev.STEP_BEGIN, {}),
                (pp_ev.PHASE_BEGIN, payload),
                (pp_ev.PHASE_END, payload),
                (pp_ev.STEP_END, {}),
            ],
        )

    def test_unregistered_hook_uses_shared_null_span(self):
        self.hook.unregister(self.handle)
        self.assertIs(self.hook.step(), pp_ev.NULL_SPAN)
        self.assertIs(self.hook.forward(micro=3), pp_ev.NULL_SPAN)
        self.assertIs(pp_ev.PipelineEventHook().step(), pp_ev.NULL_SPAN)
        with self.hook.step():
            pass
        self.assertEqual(self.events, [])


class TestPipelineP2pIssue(unittest.TestCase):
    def setUp(self):
        self.log = []
        self.handles = [_FakeReq(self.log, 'recv')]
        hook = pp_ev.PipelineEventHook()
        hook.register(lambda event, payload: self.log.append((event, payload)))
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(
            patch.object(pp_ev, 'get_pipeline_event_hook', return_value=hook)
        )
        stack.enter_context(patch.object(p2p_mod, '_timers', None))
        self.helper = P2pHelper(use_cache=True, dynamic_shape=False)
        stack.enter_context(patch.object(self.helper, '_recv_meta'))
        stack.enter_context(
            patch.object(p2p_mod, '_p2p_helper', side_effect=self._post)
        )

    def _post(self, *, wait_on_reqs, **kwargs):
        self.log.append('post')
        if wait_on_reqs:
            for req in self.handles:
                req.wait()
        return PLACEHOLDER, None, self.handles

    def test_recv_forward_emits_issue_payload(self):
        for overlap in (False, True):
            with self.subTest(overlap=overlap):
                self.log.clear()
                self.helper.recv_forward(
                    pp_first_stage=False,
                    batch_p2p_comm=False,
                    overlap_p2p_comm=overlap,
                    micro_step_id=0,
                )
                payload = {
                    'op': 'RF',
                    'micro': 0,
                    'chunk': None,
                    'is_async': overlap,
                }
                self.assertEqual(
                    self.log,
                    [(pp_ev.P2P_ISSUE_BEGIN, payload), 'post']
                    + ([] if overlap else ['recv'])
                    + [(pp_ev.P2P_ISSUE_END, payload)],
                )

    def test_recv_forward_without_micro_posts_without_events(self):
        tensor, handles = self.helper.recv_forward(
            pp_first_stage=False, batch_p2p_comm=False, overlap_p2p_comm=True
        )
        self.assertIs(tensor, PLACEHOLDER)
        self.assertIs(handles, self.handles)
        self.assertEqual(self.log, ['post'])


class TestPipelineP2pWait(unittest.TestCase):
    def setUp(self):
        self.log = []
        hook = pp_ev.PipelineEventHook()
        hook.register(lambda event, payload: self.log.append((event, payload)))
        self.wait_p2p = partial(
            pp_mod.PipelineParallelWithInterleave._wait_p2p,
            SimpleNamespace(_pp_hook=hook),
        )
        self.handles = [_FakeReq(self.log, f'req{i}') for i in range(4)]
        self.reqs = p2p_mod.P2PReqs()
        self.reqs.add_recvs(self.handles[:1])
        self.reqs.add_sends(iter(self.handles[1:3]))
        self.reqs.add_recvs([])
        self.reqs.add_recvs(self.handles[3:])

    def test_request_roles_follow_posting_order(self):
        self.assertEqual(self.reqs, self.handles)
        self.assertEqual(self.reqs.roles, ['recv', 'send', 'send', 'recv'])

    def test_wait_preserves_order_and_uses_micro_by_role(self):
        self.wait_p2p(pp_ev.DIRECTION_FORWARD, self.reqs, 10, 9)
        expected = []
        for i, (role, micro) in enumerate(
            [('recv', 10), ('send', 9), ('send', 9), ('recv', 10)]
        ):
            payload = {
                'direction': 'forward',
                'micro': micro,
                'chunk': None,
                'role': role,
            }
            expected.extend(
                [
                    (pp_ev.P2P_WAIT_BEGIN, payload),
                    f'req{i}',
                    (pp_ev.P2P_WAIT_END, payload),
                ]
            )
        self.assertEqual(self.log, expected)

    def test_wait_only_traces_known_micro_ids(self):
        self.wait_p2p(pp_ev.DIRECTION_BACKWARD, self.reqs, recv_micro=0)
        payload = {
            'direction': 'backward',
            'micro': 0,
            'chunk': None,
            'role': 'recv',
        }
        self.assertEqual(
            self.log,
            [
                (pp_ev.P2P_WAIT_BEGIN, payload),
                'req0',
                (pp_ev.P2P_WAIT_END, payload),
                'req1',
                'req2',
                (pp_ev.P2P_WAIT_BEGIN, payload),
                'req3',
                (pp_ev.P2P_WAIT_END, payload),
            ],
        )

    def test_model_can_wait_without_micro_ids(self):
        handle = pp_mod.P2PAsyncHandle(
            forward_handle_wait_fn=partial(
                self.wait_p2p, pp_ev.DIRECTION_FORWARD, self.reqs
            ),
            forward_async_comm_fn=Mock(),
            backward_handle_wait_fn=partial(
                self.wait_p2p, pp_ev.DIRECTION_BACKWARD, self.reqs
            ),
            backward_async_comm_fn=Mock(),
        )
        handle.forward_handle_wait()
        handle.backward_handle_wait()
        self.assertEqual(self.log, ['req0', 'req1', 'req2', 'req3'] * 2)

    def test_no_argument_wait_callbacks_are_supported(self):
        handle = pp_mod.P2PAsyncHandle(
            forward_handle_wait_fn=lambda: self.log.append('forward'),
            forward_async_comm_fn=Mock(),
            backward_handle_wait_fn=lambda: self.log.append('backward'),
            backward_async_comm_fn=Mock(),
        )
        handle.forward_handle_wait()
        handle.backward_handle_wait()
        self.assertEqual(self.log, ['forward', 'backward'])

    def test_wait_forwards_scheduler_micro_ids(self):
        forward_wait, backward_wait = Mock(), Mock()
        handle = pp_mod.P2PAsyncHandle(
            forward_handle_wait_fn=forward_wait,
            forward_async_comm_fn=Mock(),
            backward_handle_wait_fn=backward_wait,
            backward_async_comm_fn=Mock(),
        )
        handle.forward_handle_wait(3, 2)
        handle.backward_handle_wait(5, 4)
        forward_wait.assert_called_once_with(recv_micro=3, send_micro=2)
        backward_wait.assert_called_once_with(recv_micro=5, send_micro=4)


class TestPipelineScheduleEvents(unittest.TestCase):
    def test_no_pipeline_step_starts_after_data_preprocessing(self):
        hook = pp_ev.PipelineEventHook()
        events = []
        hook.register(lambda event, payload: events.append(event))
        stage = Mock(_pp_hook=hook, accumulate_steps=1)
        stage._forward_backward_microbatches = partial(
            pp_mod.NoPipelineParallel._forward_backward_microbatches, stage
        )

        def preprocess():
            events.append('preprocess')
            return iter(())

        data = pp_mod.PipelineDatasetPreprocessor(preprocess)
        with self.assertRaises(StopIteration):
            pp_mod.NoPipelineParallel.forward_backward_pipeline(stage, data)
        self.assertEqual(
            events,
            [
                'preprocess',
                pp_ev.STEP_BEGIN,
                pp_ev.PHASE_BEGIN,
                pp_ev.PHASE_END,
                pp_ev.STEP_END,
            ],
        )

    def test_interleave_cooldown_is_training_only(self):
        for scheduler in (
            pp_mod.PipelineParallelWithInterleave,
            pp_mod.PipelineParallelWithInterleaveFthenB,
        ):
            for forward_only in (True, False):
                with self.subTest(
                    scheduler=scheduler, forward_only=forward_only
                ):
                    hook = pp_ev.PipelineEventHook()
                    events = []
                    hook.register(
                        lambda event, payload: events.append((event, payload))
                    )
                    # Run the real phase control flow on an interior stage;
                    # replace model compute and transport with no-op calls.
                    stage = Mock(
                        _pp_hook=hook,
                        processed_steps=0,
                        _using_cache=True,
                        accumulate_steps=8,
                        num_stages=4,
                        stage_id=1,
                        num_model_chunks=2,
                        _layers=SimpleNamespace(
                            allreduce_shared_weight_gradients=Mock()
                        ),
                        _block_atten_res_opt=False,
                        _overlap_p2p_comm=False,
                        _best_unbalanced_scheduler=False,
                        _enable_timer=False,
                        _dynamic_shape=False,
                        _clear_every_step_cache=False,
                        _use_batch_p2p_comm=True,
                        input_tensors=[[], []],
                        output_tensors=[[], []],
                        output_tensor_grads=[[], []],
                    )
                    stage.is_pipeline_first_stage.return_value = False
                    stage.is_pipeline_last_stage.return_value = False
                    stage._get_virtual_pp_rank.return_value = 0
                    stage._forward_step_helper.return_value = (None, None)
                    stage._forward_backward_helper.return_value = (
                        None,
                        None,
                        None,
                    )
                    stage._rc_early_key.return_value = None
                    stage._p2p_helper.send_forward_backward_recv_forward_backward.return_value = (
                        None,
                        None,
                    )
                    scheduler.forward_backward_pipeline(
                        stage, None, scaler=None, forward_only=forward_only
                    )
                    self.assertEqual(events[0], (pp_ev.STEP_BEGIN, {}))
                    self.assertEqual(events[-1], (pp_ev.STEP_END, {}))
                    cooldown = [
                        item
                        for item in events
                        if item[1].get('phase') == 'cooldown'
                    ]
                    if forward_only:
                        self.assertEqual(cooldown, [])
                        stage._backward_step_helper.assert_not_called()
                    else:
                        micro = (
                            0
                            if scheduler
                            is pp_mod.PipelineParallelWithInterleaveFthenB
                            else 8
                        )
                        payload = {'phase': 'cooldown', 'micro': micro}
                        self.assertEqual(
                            cooldown,
                            [
                                (pp_ev.PHASE_BEGIN, payload),
                                (pp_ev.PHASE_END, payload),
                            ],
                        )
                        stage._backward_step_helper.assert_called()

    def test_balanced_memory_train_and_eval_emit_one_step_each(self):
        # Bypass distributed setup; exercise the real super() dispatch in eval.
        stage = pp_mod.VPPFhenBInBalancedMemory.__new__(
            pp_mod.VPPFhenBInBalancedMemory
        )
        nn.Layer.__init__(stage)
        stage._pp_hook = pp_ev.PipelineEventHook()
        events = []
        stage._pp_hook.register(lambda event, payload: events.append(event))
        stage._reset_user_hooks_status = Mock()
        stage._init_buffers = Mock()
        stage._using_cache = True
        stage._enable_offload_queue = False
        stage._rc_forward_count = {}
        stage._rc_backward_count = {}
        stage.processed_steps = 0
        stage.accumulate_steps = stage.num_stages = 2
        stage._wrap_data = Mock(side_effect=RuntimeError('schedule failed'))
        for forward_only in (True, False):
            with self.subTest(forward_only=forward_only):
                events.clear()
                with self.assertRaisesRegex(RuntimeError, 'schedule failed'):
                    stage.forward_backward_pipeline(
                        None, scaler=None, forward_only=forward_only
                    )
                self.assertEqual(events, [pp_ev.STEP_BEGIN, pp_ev.STEP_END])
                self.assertEqual(stage.processed_steps, 0)

    def test_pipeline_step_closes_on_schedule_error(self):
        hook = pp_ev.PipelineEventHook()
        events = []
        hook.register(lambda event, payload: events.append(event))
        stage = Mock(
            _pp_hook=hook,
            processed_steps=0,
            num_stages=2,
            stage_id=0,
            accumulate_steps=4,
        )
        stage._wrap_data.side_effect = RuntimeError('schedule failed')
        with self.assertRaisesRegex(RuntimeError, 'schedule failed'):
            pp_mod.PipelineParallel.forward_backward_pipeline(stage, None)
        self.assertEqual(events, [pp_ev.STEP_BEGIN, pp_ev.STEP_END])
        self.assertEqual(stage.processed_steps, 0)

    def test_legacy_profiling_config_warns(self):
        strategy = DistributedStrategy()
        strategy.hybrid_configs = {'pp_configs': {'profiling': True}}
        with (
            patch.object(pp_mod, 'PipelineLayer', Mock),
            patch.object(pp_mod.p2p, 'initialize_p2p_groups'),
            patch.object(
                pp_mod.pp_ev, 'get_pipeline_event_hook', pp_ev.PipelineEventHook
            ),
        ):
            hcg = Mock()
            for dimension in (
                'data',
                'model',
                'sep',
                'sharding',
                'moe_sharding',
            ):
                getattr(
                    hcg, f'get_{dimension}_parallel_world_size'
                ).return_value = 1
            hcg.get_pipe_parallel_world_size.return_value = 2
            hcg.get_stage_id.return_value = 0
            hcg.get_global_rank.return_value = 0
            with self.assertWarnsRegex(
                FutureWarning, 'pp_configs.profiling.*get_pipeline_event_hook'
            ):
                pp_mod.PipelineParallel(
                    Mock(full_name=lambda: 'test'), hcg, strategy
                )


if __name__ == "__main__":
    unittest.main()
