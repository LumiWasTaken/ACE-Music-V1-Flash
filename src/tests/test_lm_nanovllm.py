"""The pieces of the nanovllm backend that decide a token, checked without model weights."""

import importlib.util
import os
import pathlib
import unittest

HAVE_TORCH = importlib.util.find_spec("torch") is not None
HAVE_TRITON = importlib.util.find_spec("triton") is not None
HAVE_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
HAVE_COMPRESSED = importlib.util.find_spec("compressed_tensors") is not None
WORKER = HAVE_TORCH and HAVE_TRITON and HAVE_TRANSFORMERS


@unittest.skipUnless(HAVE_TORCH and HAVE_TRITON, "torch and triton are not both installed")
class Layout(unittest.TestCase):
    """The Flash loop's 24 physical layers and the cache slot of each visit."""

    def test_two_core_visits_per_depth(self):
        from acemusic.backend.pytorch.nanovllm.model import logical_layout

        self.assertEqual(logical_layout(2), (*range(8), *(tuple(range(8, 16)) * 2), *range(16, 24)))
        self.assertEqual(len(logical_layout(2)), 32)
        self.assertEqual(logical_layout(1), (*range(8), *range(8, 16), *range(16, 24)))
        self.assertEqual(len(logical_layout(1)), 24)

    def test_slots_are_per_visit_not_per_physical_layer(self):
        from acemusic.backend.pytorch.nanovllm import model as module

        # The slot assignment lives in ``LoopedQwen35.__init__``; reproduce its rule over the
        # real layer types instead of building a 24-layer model.
        types = ["linear_attention"] * 3 + ["full_attention"]
        types = types * 6
        layout = module.logical_layout(2)
        kv_slots, gdn_slots, kv_count, gdn_count = [], [], 0, 0
        for visit, physical in enumerate(layout):
            if types[physical] == "full_attention":
                kv_slots.append(kv_count)
                gdn_slots.append(-1)
                kv_count += 1
            else:
                kv_slots.append(-1)
                gdn_slots.append(gdn_count)
                gdn_count += 1
        # Eight full-attention visits, 24 linear ones, and no two visits share a slot: the
        # repeated core layers share weights, not keys or recurrent state.
        self.assertEqual(kv_count, 8)
        self.assertEqual(gdn_count, 24)
        self.assertEqual(sorted(x for x in kv_slots if x >= 0), list(range(8)))
        self.assertEqual(sorted(x for x in gdn_slots if x >= 0), list(range(24)))


@unittest.skipUnless(HAVE_TORCH and HAVE_TRITON, "torch and triton are not both installed")
class Caches(unittest.TestCase):
    """Fixed-address buffers: the graph's correctness rests on their exact behaviour."""

    def test_kv_prefill_then_decode_advances_one_row(self):
        import torch

        from acemusic.backend.pytorch.nanovllm.state import StaticKVCache

        cache = StaticKVCache(2, 16, kv_heads=2, head_dim=8, dtype=torch.float32, device="cpu")
        cache.begin_prefill(5)
        self.assertEqual(int(cache.ctx), 5)
        keys = torch.arange(5 * 2 * 8, dtype=torch.float32).reshape(1, 5, 2, 8)
        values = keys + 1
        cache.write_prefill(0, keys, values)
        self.assertTrue(torch.equal(cache.k[0, :5], keys[0]))
        self.assertTrue(torch.equal(cache.v[0, :5], values[0]))

        index = cache.begin_decode()
        self.assertEqual(int(index), 5)
        self.assertEqual(int(cache.ctx), 6)
        row = torch.full((1, 2, 8), 7.0)
        cache.write_decode(0, index, row, row * 2)
        self.assertTrue(torch.equal(cache.k[0, 5], row[0]))
        self.assertTrue(torch.equal(cache.v[0, 5], row[0] * 2))

        cache.reset()
        self.assertEqual(int(cache.ctx), 0)

    def test_a_prefix_longer_than_the_cache_is_refused(self):
        import torch

        from acemusic.backend.pytorch.nanovllm.state import StaticKVCache

        cache = StaticKVCache(1, 4, kv_heads=1, head_dim=2, dtype=torch.float32, device="cpu")
        with self.assertRaises(ValueError):
            cache.begin_prefill(5)

    def test_recurrent_state_round_trips_and_is_float32(self):
        import torch

        from acemusic.backend.pytorch.nanovllm.state import GDNStateCache

        cache = GDNStateCache(
            2, conv_dim=12, conv_kernel=4, num_v_heads=2, head_k_dim=3, head_v_dim=5, dtype=torch.float32, device="cpu"
        )
        # causal_conv1d_update expects kernel - 1 columns.
        self.assertEqual(cache.conv.shape, (2, 1, 12, 3))
        self.assertEqual(cache.rec.dtype, torch.float32)

        cache.conv[1].fill_(3.0)
        cache.rec[1].fill_(5.0)
        saved = cache.snapshot()
        cache.reset()
        self.assertEqual(float(cache.rec.abs().sum()), 0.0)
        cache.restore(saved)
        self.assertTrue(torch.equal(cache.conv[1], torch.full_like(cache.conv[1], 3.0)))
        self.assertTrue(torch.equal(cache.rec[1], torch.full_like(cache.rec[1], 5.0)))


@unittest.skipUnless(HAVE_TORCH and HAVE_TRITON, "torch and triton are not both installed")
class DeltaRule(unittest.TestCase):
    """The decode recurrence, which must stay in float32."""

    def test_one_token_matches_a_hand_written_update(self):
        import torch

        from acemusic.backend.pytorch.nanovllm.gdn import _torch_recurrent

        torch.manual_seed(0)
        heads, k_dim, v_dim = 2, 4, 3
        query = torch.randn(1, 1, heads, k_dim)
        key = torch.randn(1, 1, heads, k_dim)
        value = torch.randn(1, 1, heads, v_dim)
        decay = -torch.rand(1, 1, heads)
        beta = torch.rand(1, 1, heads)
        initial = torch.randn(1, heads, k_dim, v_dim)

        out, last = _torch_recurrent(
            query, key, value, g=decay, beta=beta, initial_state=initial, output_final_state=True
        )

        q = query[0, 0] * torch.rsqrt((query[0, 0] ** 2).sum(-1, keepdim=True) + 1e-6) / k_dim**0.5
        k = key[0, 0] * torch.rsqrt((key[0, 0] ** 2).sum(-1, keepdim=True) + 1e-6)
        state = initial[0] * decay[0, 0].exp()[..., None, None]
        delta = (value[0, 0] - (state * k[..., None]).sum(-2)) * beta[0, 0][..., None]
        state = state + k[..., None] * delta[..., None, :]
        want = (state * q[..., None]).sum(-2)

        self.assertLess(float((out[0, 0] - want).abs().max()), 1e-6)
        self.assertLess(float((last[0] - state).abs().max()), 1e-6)
        self.assertEqual(last.dtype, torch.float32)

    def test_the_output_keeps_the_input_dtype(self):
        import torch

        from acemusic.backend.pytorch.nanovllm.gdn import _torch_recurrent

        query = torch.randn(1, 2, 2, 4, dtype=torch.bfloat16)
        out, state = _torch_recurrent(
            query,
            query,
            torch.randn(1, 2, 2, 3, dtype=torch.bfloat16),
            g=-torch.rand(1, 2, 2),
            beta=torch.rand(1, 2, 2),
            initial_state=None,
            output_final_state=True,
        )
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(state.dtype, torch.float32)


@unittest.skipUnless(HAVE_TORCH and HAVE_TRITON, "torch or triton is not installed")
class FusedDeltaRule(unittest.TestCase):
    """The one-launch decode step has to equal the Torch chain, state included."""

    def setUp(self):
        import torch

        from acemusic.backend.pytorch.nanovllm import gdn

        if not torch.cuda.is_available():
            raise unittest.SkipTest("the fused step needs a GPU")
        if not gdn.GDN_FUSED:
            raise unittest.SkipTest("ACEMUSIC_NANOVLLM_GDN_FUSED switched the step off")
        self.gdn = gdn

    def test_it_reproduces_the_torch_chain_and_its_state(self):
        import torch
        import torch.nn.functional as F

        gdn = self.gdn
        torch.manual_seed(0)
        heads, k_dim, v_dim = 2, 4, 8
        key_dim = heads * k_dim
        device = "cuda"

        mixed = torch.randn(2 * key_dim + heads * v_dim, dtype=torch.bfloat16, device=device)
        beta = torch.randn(heads, dtype=torch.bfloat16, device=device)
        a = torch.randn(heads, dtype=torch.bfloat16, device=device)
        z = torch.randn(heads, v_dim, dtype=torch.bfloat16, device=device)
        state = torch.randn(1, heads, k_dim, v_dim, dtype=torch.float32, device=device) * 0.1
        A_log = torch.randn(heads, dtype=torch.bfloat16, device=device) * 0.05
        dt_bias = torch.rand(heads, dtype=torch.bfloat16, device=device)
        weight = torch.randn(v_dim, dtype=torch.bfloat16, device=device) * 0.1 + 0.5

        want_state = state.clone()
        core, last = gdn._torch_recurrent(
            mixed[:key_dim].reshape(1, 1, heads, k_dim),
            mixed[key_dim : 2 * key_dim].reshape(1, 1, heads, k_dim),
            mixed[2 * key_dim :].reshape(1, 1, heads, v_dim),
            g=-A_log.float().exp() * F.softplus(a.reshape(1, 1, heads).float() + dt_bias),
            beta=beta.reshape(1, 1, heads).sigmoid(),
            initial_state=want_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        want_state.copy_(last)
        core = core.to(torch.bfloat16).reshape(-1, v_dim)
        want = (F.rms_norm(core, (v_dim,), weight, 1e-6) * F.silu(z.float()).to(core.dtype)).reshape(-1)

        got = gdn.fused_decode(mixed, beta, a, z, state, A_log, dt_bias, weight, 1e-6, torch.bfloat16).reshape(-1)

        cosine = F.cosine_similarity(got.float(), want.float(), dim=0).item()
        self.assertGreater(cosine, 0.999999)
        self.assertLess(float((got.float() - want.float()).abs().max()), 1e-4)
        self.assertLess(float((state - want_state).abs().max()), 1e-6)


@unittest.skipUnless(HAVE_TORCH and HAVE_TRITON, "torch or triton is not installed")
class DecodeMode(unittest.TestCase):
    """The decode attention can be switched off without touching the code."""

    def test_unknown_values_are_refused(self):
        from acemusic.backend.pytorch.nanovllm import attention

        previous = os.environ.get("ACEMUSIC_NANOVLLM_DECODE_ATTN")
        try:
            os.environ["ACEMUSIC_NANOVLLM_DECODE_ATTN"] = "cudnn"
            with self.assertRaises(ValueError):
                attention.decode_mode()
            os.environ.pop("ACEMUSIC_NANOVLLM_DECODE_ATTN")
            self.assertEqual(attention.decode_mode(), "triton")
            os.environ["ACEMUSIC_NANOVLLM_DECODE_ATTN"] = "sdpa"
            self.assertEqual(attention.decode_mode(), "sdpa")
        finally:
            if previous is None:
                os.environ.pop("ACEMUSIC_NANOVLLM_DECODE_ATTN", None)
            else:
                os.environ["ACEMUSIC_NANOVLLM_DECODE_ATTN"] = previous


@unittest.skipUnless(WORKER, "torch, triton or transformers is not installed")
class Sampling(unittest.TestCase):
    """The worker must sample with the released recipe, not a copy of it."""

    def test_the_worker_reuses_the_reference_sampler(self):
        from acemusic.backend.pytorch import lm_nanovllm, lm_transformers

        self.assertIs(lm_nanovllm.penalize, lm_transformers.penalize)
        self.assertIs(lm_nanovllm.truncate, lm_transformers.truncate)

    def test_one_sequence_is_declared(self):
        from acemusic.backend.pytorch.lm_nanovllm import AceMusicFlashNanoVLLMLM

        self.assertEqual(AceMusicFlashNanoVLLMLM.max_batch, 1)


@unittest.skipUnless(HAVE_TORCH and HAVE_TRITON, "torch and triton are not both installed")
class WindowPenalty(unittest.TestCase):
    """The worker's device-side window must price the rows the Python count priced.

    The worker keeps the repetition penalty's window on the card, because handing the (row,
    factor) pairs to the device once per token cost about 0.9 ms of a 19 ms token on this
    ROCm build. These checks pin that arithmetic against the reference count, which stays the
    definition of the recipe.
    """

    @staticmethod
    def stand(row_of, device):
        import types

        from acemusic.backend.pytorch import lm_nanovllm

        class Stand:
            penalize = lm_nanovllm.AceMusicFlashNanoVLLMLM.penalize
            _penalty_window = lm_nanovllm.AceMusicFlashNanoVLLMLM._penalty_window
            _penalty_factors = lm_nanovllm.AceMusicFlashNanoVLLMLM._penalty_factors
            _penalty_rows = staticmethod(lm_nanovllm.AceMusicFlashNanoVLLMLM._penalty_rows)

        stand = Stand()
        stand.runner = types.SimpleNamespace(device=device)
        stand.row_of = row_of
        stand.ring = None
        stand.ring_len = 0
        stand.ring_at = 0
        stand.factor_table = None
        stand.factor_key = None
        return stand

    @staticmethod
    def previous_branch(logits, history, penalty, window, row_of):
        """The narrowing branch the worker used before the window moved to the card."""
        from acemusic.backend.pytorch.lm_transformers import _apply_penalty

        counts = {}
        for token in history[-window:]:
            row = row_of.get(token)
            if row is not None:
                counts[row] = counts.get(row, 0) + 1
        if not counts:
            return logits
        return _apply_penalty(logits, list(counts), [float(penalty) ** count for count in counts.values()])

    def test_the_library_fallback_matches_the_reference(self):
        import torch

        from acemusic.backend.pytorch.lm_transformers import penalize

        torch.manual_seed(0)
        stand = self.stand(None, torch.device("cpu"))
        logits = torch.randn(4096) * 3.0
        history = []
        for _ in range(200):
            history.append(int(torch.randint(0, 4096, (1,)).item()))
            window = stand._penalty_window(history, 64)
            table = stand._penalty_factors(1.05, 64)
            self.assertTrue(
                torch.equal(penalize(logits, history, 1.05, 64), stand._penalty_rows(logits, window, table, 64))
            )

    def test_the_device_kernel_matches_the_reference(self):
        import torch

        from acemusic.backend.pytorch import lm_nanovllm
        from acemusic.backend.pytorch.lm_transformers import penalize

        if not torch.cuda.is_available() or lm_nanovllm.triton is None:
            raise unittest.SkipTest("the single-launch penalty needs triton and a GPU")
        torch.manual_seed(0)
        stand = self.stand(None, torch.device("cuda"))
        logits = torch.randn(32768, device="cuda") * 3.0
        history = []
        for _ in range(120):
            history.append(int(torch.randint(0, 32768, (1,)).item()))
            self.assertTrue(torch.equal(penalize(logits, history, 1.05, 64), stand.penalize(logits, history, 1.05, 64)))
        # The rows handed in must survive untouched: the kernel writes a copy.
        before = logits.clone()
        stand.penalize(logits, history, 1.05, 64)
        self.assertTrue(torch.equal(logits, before))

    def test_device_penalty_rounds_like_torch_on_a_narrowed_head(self):
        import torch

        from acemusic.backend.pytorch import lm_nanovllm

        if not torch.cuda.is_available() or lm_nanovllm.triton is None:
            raise unittest.SkipTest("the single-launch penalty needs triton and a GPU")
        row_of = {70000: 0, 70001: 1, 70002: 2}
        stand = self.stand(row_of, torch.device("cuda"))
        # The first quotient differs by one float32 ULP with approximate division on CUDA.
        logits = torch.tensor([0.38336384296417236, -0.5, 3.0], device="cuda")
        history = []
        for token in (70000, 70001, 70002, 70002, 79999, 70000, 70001):
            history.append(token)
            expected = self.previous_branch(logits, history, 1.05, 5, row_of)
            self.assertTrue(torch.equal(stand.penalize(logits, history, 1.05, 5), expected))

    def test_it_matches_the_narrowing_branch_and_drops_unscored_ids(self):
        import torch

        torch.manual_seed(0)
        scored = sorted(range(70000, 70400))
        row_of = {token: row for row, token in enumerate(scored)}
        stand = self.stand(row_of, torch.device("cpu"))
        logits = torch.randn(len(scored)) * 3.0
        history = []
        for _ in range(200):
            # Two thirds of the draws land on ids the narrowed head does not score.
            history.append(int(torch.randint(69800, 70600, (1,)).item()))
            self.assertTrue(
                torch.equal(
                    self.previous_branch(logits, history, 1.05, 64, row_of), stand.penalize(logits, history, 1.05, 64)
                )
            )

    def test_a_restart_and_a_bulk_refill_rebuild_the_window(self):
        import torch

        torch.manual_seed(0)
        scored = sorted(range(70000, 70400))
        row_of = {token: row for row, token in enumerate(scored)}
        stand = self.stand(row_of, torch.device("cpu"))
        logits = torch.randn(len(scored)) * 3.0
        stand.penalize(logits, [70005, 70006, 70007, 70005, 70005], 1.05, 64)
        # A shorter history is a new stage: the window must be rebuilt, not reused.
        self.assertTrue(
            torch.equal(
                self.previous_branch(logits, [70009, 70009], 1.05, 64, row_of),
                stand.penalize(logits, [70009, 70009], 1.05, 64),
            )
        )
        # A history longer than the window arrives in one go.
        bulk = [scored[int(index % 200)] for index in range(150)]
        self.assertTrue(
            torch.equal(
                self.previous_branch(logits, bulk, 1.05, 64, row_of), stand.penalize(logits, list(bulk), 1.05, 64)
            )
        )

    def test_a_disabled_penalty_hands_the_rows_back_untouched(self):
        import torch

        stand = self.stand(None, torch.device("cpu"))
        logits = torch.randn(64)
        for penalty, window, history in ((1.0, 64, [1, 2, 3]), (1.05, 0, [1, 2, 3]), (1.05, 64, [])):
            self.assertIs(stand.penalize(logits, history, penalty, window), logits)


@unittest.skipUnless(HAVE_TORCH and HAVE_TRITON, "torch and triton are not both installed")
class PackedWeights(unittest.TestCase):
    """The decode kernel must agree with dequantizing the same weights, on the CPU-free path."""

    def test_the_width_comes_from_the_environment_or_the_checkpoint(self):
        from acemusic.backend.pytorch.nanovllm import quant

        previous = os.environ.get("ACEMUSIC_NANOVLLM_BITS")
        try:
            # Unset means "as the checkpoint says, else the worker's default width".
            os.environ.pop("ACEMUSIC_NANOVLLM_BITS", None)
            self.assertIsNone(quant.requested_bits())
            self.assertEqual(quant.DEFAULT_BITS, 4)
            for raw, expected in (("16", 16), ("4", 4), ("8", 8), ("6", 4), ("", None), ("wide", 4)):
                os.environ["ACEMUSIC_NANOVLLM_BITS"] = raw
                self.assertEqual(quant.requested_bits(), expected, raw)
        finally:
            if previous is None:
                os.environ.pop("ACEMUSIC_NANOVLLM_BITS", None)
            else:
                os.environ["ACEMUSIC_NANOVLLM_BITS"] = previous

    def test_only_whole_blocks_are_packed(self):
        import torch

        from acemusic.backend.pytorch.nanovllm import quant

        whole = torch.nn.Linear(2048, 512, bias=False)
        partial = torch.nn.Linear(2048, 12, bias=False)
        biased = torch.nn.Linear(2048, 512, bias=True)
        # 1 000 input columns cannot be tiled by the kernel's block either.
        narrow = torch.nn.Linear(1000, 512, bias=False)
        for module, expected in ((whole, True), (partial, False), (biased, False), (narrow, False)):
            self.assertEqual(quant.eligible(module), expected, module)

    @unittest.skipUnless(HAVE_TRITON, "triton is not installed")
    def test_packing_matches_dequantization_at_eight_and_four_bits(self):
        import torch

        from acemusic.backend.pytorch.nanovllm import quant

        if not torch.cuda.is_available():
            self.skipTest("the packed kernel needs a GPU")
        device = "cuda"
        weight = torch.randn(512, 2048, device=device, dtype=torch.bfloat16) * 0.02
        probe = torch.randn(1, 1, 2048, device=device, dtype=torch.bfloat16)
        for kind in (quant.Int8Linear, quant.Int4Linear):
            layer = kind(weight).to(device)
            fast = layer(probe).reshape(-1)
            reference = torch.empty(512, 2048, dtype=torch.bfloat16, device=device)
            layer._unpack(reference)
            slow = torch.nn.functional.linear(probe, reference).reshape(-1)
            cosine = torch.nn.functional.cosine_similarity(fast.float(), slow.float(), dim=0)
            self.assertGreater(cosine.item(), 0.9999, kind.__name__)
            # The packing itself must stay inside the levels of its width: 127 codes, or a
            # nibble holding ``value + 8`` for -8..7.
            packed = layer.qweight
            if kind is quant.Int8Linear:
                self.assertLessEqual(int(packed.abs().max()), 127)
            else:
                self.assertLessEqual(int((packed & 0x0F).max()), 15)
                self.assertLessEqual(int((packed >> 4).max()), 15)


@unittest.skipUnless(HAVE_TORCH and HAVE_COMPRESSED, "torch or compressed-tensors is not installed")
class CompressedCheckpoints(unittest.TestCase):
    """LLM Compressor's pack-quantized format, read through compressed-tensors' unpacker."""

    @staticmethod
    def scheme(bits, group, symmetric=True, activations=None):
        return {"bits": bits, "group": group, "symmetric": symmetric, "activations": activations}

    @staticmethod
    def tensors(bits, group=128, symmetric=True, shape=(512, 2048), seed=0):
        """A deployment-shaped fixture: what ``oneshot`` + ``save_compressed`` writes."""
        import torch
        from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
        from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme

        generator = torch.Generator().manual_seed(seed)
        weight = torch.randn(*shape, generator=generator) * 0.02
        scale = weight.reshape(shape[0], shape[1] // group, group).abs().amax(-1) / (2 ** (bits - 1) - 1)
        state = {"weight": weight, "weight_scale": scale}
        if not symmetric:
            state["weight_zero_point"] = torch.randint(
                -4, 5, (shape[0], shape[1] // group), generator=generator, dtype=torch.int8
            )
        scheme = QuantizationScheme(
            targets=["Linear"],
            weights=QuantizationArgs(
                num_bits=bits, type="int", symmetric=symmetric, strategy="group", group_size=group, dynamic=False
            ),
            format="pack-quantized",
        )
        stored = PackedQuantizationCompressor.compress(state, scheme)
        # LLM Compressor writes the scales in the model dtype; keep the fixture the same.
        stored["weight_scale"] = stored["weight_scale"].to(torch.bfloat16)
        return stored

    def test_the_pack_quantized_preset_is_accepted(self):
        from acemusic.backend.pytorch.nanovllm import quant

        config = {
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "format": "pack-quantized",
                "config_groups": {
                    "group_0": {
                        "targets": ["Linear"],
                        "format": "pack-quantized",
                        "input_activations": None,
                        "weights": {
                            "type": "int",
                            "num_bits": 4,
                            "strategy": "group",
                            "group_size": 128,
                            "symmetric": True,
                            "dynamic": False,
                        },
                    }
                },
            }
        }
        self.assertEqual(
            quant.checkpoint_scheme(config), {"bits": 4, "group": 128, "symmetric": True, "activations": None}
        )
        self.assertIsNone(quant.checkpoint_scheme({}))

        # W8A8 is a different deployment format with its own activations field.
        group = config["quantization_config"]["config_groups"]["group_0"]
        group["format"] = "int-quantized"
        group["weights"] = {"type": "int", "num_bits": 8, "strategy": "channel", "symmetric": True, "dynamic": False}
        group["input_activations"] = {
            "type": "int",
            "num_bits": 8,
            "strategy": "token",
            "dynamic": True,
            "symmetric": True,
        }
        config["quantization_config"]["format"] = "int-quantized"
        self.assertEqual(
            quant.checkpoint_scheme(config), {"bits": 8, "group": None, "symmetric": True, "activations": "int8"}
        )

        # FP8 is not implemented; it must be refused by name, not silently dequantized.
        group["input_activations"] = {
            "type": "float",
            "num_bits": 8,
            "strategy": "token",
            "dynamic": True,
            "symmetric": True,
        }
        with self.assertRaisesRegex(ValueError, "INT8 activation"):
            quant.checkpoint_scheme(config)

        # Activation quantisation only ships with the int-quantized format.
        group["weights"] = {
            "type": "int",
            "num_bits": 8,
            "strategy": "group",
            "group_size": 128,
            "symmetric": True,
            "dynamic": False,
        }
        group["input_activations"] = {
            "type": "int",
            "num_bits": 8,
            "strategy": "token",
            "dynamic": True,
            "symmetric": True,
        }
        config["quantization_config"]["format"] = "pack-quantized"
        group["format"] = "pack-quantized"
        with self.assertRaisesRegex(ValueError, "int_quantized"):
            quant.checkpoint_scheme(config)

        group["input_activations"] = None
        group["weights"] = {"type": "int", "num_bits": 8, "strategy": "channel", "symmetric": True, "dynamic": False}
        config["quantization_config"]["format"] = "float-quantized"
        group["format"] = None
        with self.assertRaisesRegex(ValueError, "CompressionFormat.pack_quantized"):
            quant.checkpoint_scheme(config)

    def test_the_checkpoints_integers_are_read_as_written(self):
        import torch

        from acemusic.backend.pytorch.nanovllm import quant

        for bits, group, symmetric in ((4, 128, True), (8, 128, True), (4, 64, False)):
            tensors = self.tensors(bits, group=group, symmetric=symmetric)
            holder = torch.nn.Module()
            holder.proj = torch.nn.Linear(2048, 512, bias=False)
            self.assertEqual(quant.adopt(holder, {"proj": tensors}, self.scheme(bits, group, symmetric)), 1)
            layer = holder.proj
            buffer = torch.empty(512, 2048, dtype=torch.bfloat16)
            layer._unpack(buffer)
            values = quant.unpack_words(tensors["weight_packed"], bits, (512, 2048))
            scale = tensors["weight_scale"].to(torch.bfloat16).repeat_interleave(group, dim=1)
            want = values.to(torch.bfloat16) * scale
            if not symmetric:
                zero = quant.unpack_words(tensors["weight_zero_point"], bits, (512, 2048 // group), packed_dim=0)
                want = (values.to(torch.bfloat16) - zero.to(torch.bfloat16).repeat_interleave(group, dim=1)) * scale
            # Only the nibble order changed, so the dequantized values must be identical.
            self.assertTrue(torch.equal(buffer, want), (bits, group, symmetric))

    def test_projection_fusion_concatenates_the_packed_rows(self):
        import torch

        from acemusic.backend.pytorch.nanovllm import quant
        from acemusic.backend.pytorch.nanovllm.layers import fuse

        holder = torch.nn.Module()
        holder.left = torch.nn.Linear(2048, 256, bias=False)
        holder.right = torch.nn.Linear(2048, 256, bias=False)
        quant.adopt(
            holder,
            {"left": self.tensors(8, shape=(256, 2048), seed=1), "right": self.tensors(8, shape=(256, 2048), seed=2)},
            self.scheme(8, 128),
        )
        merged = fuse((holder.left, holder.right))
        self.assertIsInstance(merged, quant.Int8Linear)
        self.assertEqual(merged.out_features, 512)
        buffer = torch.empty(512, 2048, dtype=torch.bfloat16)
        merged._unpack(buffer)
        for start, layer in ((0, holder.left), (256, holder.right)):
            alone = torch.empty(256, 2048, dtype=torch.bfloat16)
            layer._unpack(alone)
            self.assertTrue(torch.equal(buffer[start : start + 256], alone))

    @unittest.skipUnless(HAVE_TRITON, "triton is not installed")
    def test_the_decode_kernel_agrees_with_the_checkpoint_dequantization(self):
        import torch

        from acemusic.backend.pytorch.nanovllm import quant

        if not torch.cuda.is_available():
            self.skipTest("the packed kernel needs a GPU")
        device = "cuda"
        probe = torch.randn(1, 1, 2048, device=device, dtype=torch.bfloat16)
        for bits, group, symmetric in ((8, 128, True), (4, 128, True), (4, 64, False)):
            holder = torch.nn.Module()
            holder.proj = torch.nn.Linear(2048, 512, bias=False)
            quant.adopt(
                holder,
                {"proj": self.tensors(bits, group=group, symmetric=symmetric)},
                self.scheme(bits, group, symmetric),
            )
            layer = holder.proj.to(device)
            fast = layer(probe).reshape(-1)
            reference = torch.empty(512, 2048, dtype=torch.bfloat16, device=device)
            layer._unpack(reference)
            slow = torch.nn.functional.linear(probe, reference).reshape(-1)
            cosine = torch.nn.functional.cosine_similarity(fast.float(), slow.float(), dim=0)
            self.assertGreater(float(cosine), 0.9999, (bits, group, symmetric))

    def test_prefill_tiles_respect_the_matrix_instruction_minimum(self):
        """``tl.dot`` needs at least 16 rows and columns, whatever the batch size."""
        from acemusic.backend.pytorch.nanovllm import quant

        for rows in (2, 8, 16, 17, 64, 65, 256, 257, 1024):
            block_m, block_n = quant.gemm_tiles(rows)
            self.assertGreaterEqual(block_m, 16, rows)
            self.assertGreaterEqual(block_n, 16, rows)

    @unittest.skipUnless(HAVE_TRITON, "triton is not installed")
    def test_the_prefill_gemm_multiplies_the_same_weights(self):
        """Several rows at once dequantize in registers and must match the scratch path."""
        import torch

        from acemusic.backend.pytorch.nanovllm import quant

        if not torch.cuda.is_available():
            self.skipTest("the fused kernel needs a GPU")
        device = "cuda"
        for bits, group, symmetric in ((8, 128, True), (4, 128, True), (4, 64, False)):
            holder = torch.nn.Module()
            holder.proj = torch.nn.Linear(2048, 512, bias=False)
            quant.adopt(
                holder,
                {"proj": self.tensors(bits, group=group, symmetric=symmetric)},
                self.scheme(bits, group, symmetric),
            )
            layer = holder.proj.to(device)
            # Below the threshold the layer chooses the fused kernel on its own.
            self.assertLess(219, quant.GEMM_MAX_ROWS)
            for rows in (2, 8, 17, 219):
                x = torch.randn(rows, 2048, device=device, dtype=torch.bfloat16)
                fast = layer(x).float().reshape(-1)
                reference = torch.empty(512, 2048, dtype=torch.bfloat16, device=device)
                layer._unpack(reference)
                slow = torch.nn.functional.linear(x, reference).float().reshape(-1)
                cosine = torch.nn.functional.cosine_similarity(fast, slow, dim=0)
                self.assertGreater(float(cosine), 0.9999, (bits, group, symmetric, rows))
            # Above it the scratch path is the faster one and still has to answer.
            x = torch.randn(quant.GEMM_MAX_ROWS + 8, 2048, device=device, dtype=torch.bfloat16)
            wide = layer(x)
            self.assertEqual(tuple(wide.shape), (quant.GEMM_MAX_ROWS + 8, 512))

    @unittest.skipUnless(HAVE_TRITON, "triton is not installed")
    def test_the_w8a8_integer_path_multiplies_the_same_weights(self):
        """The int8 activation path must match dequantizing the weight and using bfloat16."""
        import torch

        from acemusic.backend.pytorch.nanovllm import quant

        if not torch.cuda.is_available():
            self.skipTest("the integer kernel needs a GPU")
        device = "cuda"
        generator = torch.Generator().manual_seed(7)
        weight = torch.randn(512, 2048, generator=generator) * 0.02
        scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        stored = {
            "weight": torch.round(weight / scale).clamp_(-127, 127).to(torch.int8),
            "weight_scale": scale.to(torch.bfloat16),
        }
        holder = torch.nn.Module()
        holder.proj = torch.nn.Linear(2048, 512, bias=False)
        quant.adopt(holder, {"proj": stored}, self.scheme(8, None, activations="int8"))
        layer = holder.proj.to(device)
        self.assertIsInstance(layer, quant.Int8A8Linear)

        reference = torch.empty(512, 2048, dtype=torch.bfloat16, device=device)
        layer._unpack(reference)
        for rows in (1, 8, 219):
            x = torch.randn(rows, 2048, device=device, dtype=torch.bfloat16)
            fast = layer(x).float().reshape(-1)
            slow = torch.nn.functional.linear(x, reference).float().reshape(-1)
            cosine = torch.nn.functional.cosine_similarity(fast, slow, dim=0)
            # Int8 activations are the extra rounding this format makes: 8 bits over a row's
            # largest magnitude, so the answer stays within a fraction of a percent.
            self.assertGreater(float(cosine), 0.999, rows)

    def test_the_activation_quantizer_is_symmetric_per_row(self):
        import torch

        from acemusic.backend.pytorch.nanovllm import quant

        x = torch.tensor([[1.0, -2.0, 0.5, 0.0], [0.01, 0.0, 0.0, 0.0]])
        q, scale = quant.quantize_rows(x)
        self.assertEqual(q.dtype, torch.int8)
        # The row's largest magnitude maps to 127 and the sign is kept.
        self.assertEqual(int(q[0].abs().max()), 127)
        self.assertEqual(int(q[0][1]), -127)
        self.assertEqual(int(q[1].abs().max()), 127)
        restored = q.float() * scale[:, None]
        self.assertLess(float((restored - x).abs().max()), float(scale.max()))


@unittest.skipUnless(HAVE_TORCH and HAVE_TRITON, "torch and triton are not both installed")
class BlockExtend(unittest.TestCase):
    """A verification block: cache rows and attention mask, checked without model weights."""

    def test_a_block_advances_the_length_by_its_width(self):
        import torch

        from acemusic.backend.pytorch.nanovllm.state import StaticKVCache

        cache = StaticKVCache(1, 16, kv_heads=1, head_dim=2, dtype=torch.float32, device="cpu")
        cache.begin_prefill(3)
        index = cache.begin_decode(4)
        self.assertEqual(int(index), 3)
        self.assertEqual(int(cache.ctx), 7)
        keys = torch.arange(4 * 1 * 2, dtype=torch.float32).reshape(4, 1, 2)
        cache.write_decode(0, index, keys, keys * 10)
        # Row ``i`` of the block lands at position ``index + i``, in order.
        self.assertTrue(torch.equal(cache.k[0, 3:7], keys))
        self.assertTrue(torch.equal(cache.v[0, 3:7], keys * 10))

    def test_each_block_row_sees_itself_and_no_later_row(self):
        import torch

        from acemusic.backend.pytorch.nanovllm.attention import extend_attention
        from acemusic.backend.pytorch.nanovllm.state import StaticKVCache

        torch.manual_seed(0)
        cache = StaticKVCache(1, 8, kv_heads=1, head_dim=4, dtype=torch.float32, device="cpu")
        cache.begin_prefill(2)
        cache.k[0, :2] = torch.randn(2, 1, 4)
        cache.v[0, :2] = torch.randn(2, 1, 4)
        rows = 2
        index = cache.begin_decode(rows)
        block_k = torch.randn(rows, 1, 4)
        block_v = torch.randn(rows, 1, 4)
        cache.write_decode(0, index, block_k, block_v)
        queries = torch.randn(rows, 1, 4)
        fused = extend_attention(queries, cache, 0, scale=1.0)

        # The same arithmetic by hand: row ``i`` reads positions 0 .. 2 + i.
        for row in range(rows):
            keys = cache.k[0, : 2 + row + 1]
            values = cache.v[0, : 2 + row + 1]
            scores = queries[row, 0] @ keys[:, 0].T
            weights = torch.softmax(scores, dim=-1)
            self.assertLess(float((fused[row, 0] - weights @ values[:, 0]).abs().max()), 1e-5)


@unittest.skipUnless(HAVE_TORCH and HAVE_TRITON, "torch and triton are not both installed")
class Taps(unittest.TestCase):
    """The DSpark drafter reads a concatenation of the target's layers, in checkpoint order."""

    def test_features_are_concatenated_in_the_requested_order(self):
        import torch

        from acemusic.backend.pytorch.nanovllm.speculative import tap_buffer, tap_features

        buffer = tap_buffer((1, 8))
        self.assertEqual(sorted(buffer), [1, 8])
        buffer[1] = torch.zeros(1, 3, 2)
        buffer[8] = torch.ones(1, 3, 2)
        features = tap_features(buffer, (1, 8))
        self.assertEqual(tuple(features.shape), (3, 4))
        self.assertTrue(torch.equal(features[:, :2], torch.zeros(3, 2)))
        self.assertTrue(torch.equal(features[:, 2:], torch.ones(3, 2)))

    def test_a_missing_tap_names_the_layer(self):
        import torch

        from acemusic.backend.pytorch.nanovllm.speculative import tap_features

        with self.assertRaises(KeyError):
            tap_features({1: torch.zeros(1, 2, 2)}, (1, 8))


@unittest.skipUnless(WORKER and HAVE_COMPRESSED, "the worker needs torch, transformers and a GPU")
class Speculation(unittest.TestCase):
    """The round has to commit exactly what one-at-a-time decoding would, and reprice nothing.

    These tests load the released weights from ``models/``, so they are opt-in:
    ``ACEMUSIC_TEST_WEIGHTS=1 python -m unittest tests.test_lm_nanovllm``.
    """

    BLOCK = 4

    @classmethod
    def setUpClass(cls):
        import torch

        if os.environ.get("ACEMUSIC_TEST_WEIGHTS") != "1":
            raise unittest.SkipTest("set ACEMUSIC_TEST_WEIGHTS=1 to load the released weights")
        if not torch.cuda.is_available():
            raise unittest.SkipTest("the block path needs a GPU")
        for directory in ("lm", "drafter"):
            path = pathlib.Path("models") / directory / "model.safetensors"
            if not path.is_file():
                raise unittest.SkipTest(f"{path} is not installed")
        from transformers import AutoTokenizer

        from acemusic.lm import contract

        tokenizer = AutoTokenizer.from_pretrained("models/lm", extra_special_tokens={})
        cls.first, last = contract.validate_music_tokenizer(tokenizer)
        cls.rows = sorted({*range(cls.first, last + 1), *contract.stop_token_ids(tokenizer)})

    def build(self):
        from acemusic.backend.pytorch.nanovllm.runner import NanoVLLMRunner

        runner = NanoVLLMRunner("models/lm", device="cuda")
        runner.set_vocabulary(self.rows)
        return runner

    def test_a_block_scores_what_the_same_tokens_score_one_at_a_time(self):
        import torch

        runner = self.build()
        try:
            prefix = [self.first + index for index in range(24)]
            block = [self.first + 100 + index for index in range(5)]
            runner.prefill(prefix)
            stepwise = [runner.decode(token).clone() for token in block]
            runner.prefill(prefix)
            together = runner.extend(block)
            for single, batched in zip(stepwise, together):
                # The block dequantizes its tiles in registers and the single row takes the
                # GEMV path, so the two agree to rounding rather than bit for bit.
                cosine = torch.nn.functional.cosine_similarity(single.float(), batched.float(), dim=-1).item()
                self.assertGreater(cosine, 0.995)
        finally:
            runner.release()

    def test_committing_a_prefix_leaves_the_caches_where_decoding_would(self):
        runner = self.build()
        try:
            prefix = [self.first + index for index in range(24)]
            block = [self.first + 200 + index for index in range(4)]
            runner.prefill(prefix)
            runner.verify(block)
            runner.commit(2, block)
            self.assertEqual(runner.position, 24 + 2)
            self.assertEqual(int(runner.kv.ctx), 24 + 2)
            # The tail of the block is gone: the next row is written where row 2 was.
            runner.extend(block[:1])
            self.assertEqual(int(runner.kv.ctx), 24 + 3)
        finally:
            runner.release()

    def test_a_greedy_round_commits_the_tokens_plain_decoding_writes(self):
        from acemusic.backend.pytorch.nanovllm.dspark import DSparkDrafter
        from acemusic.backend.pytorch.nanovllm.speculative import greedy_round, tap_buffer, tap_features

        runner = self.build()
        try:
            drafter = DSparkDrafter(
                "models/drafter",
                embed=runner.model.embed,
                head=runner._head,
                rows=runner.vocabulary,
                device=runner.device,
                dtype=runner.dtype,
                context=runner.context,
                count=self.BLOCK,
            )

            def warm():
                taps = tap_buffer(drafter.taps)
                logits = runner.prefill([self.first + index for index in range(6)], taps)
                drafter.reset()
                drafter.append(tap_features(taps, drafter.taps))
                for _ in range(32):
                    logits = runner.decode(int(runner.vocabulary[int(logits.argmax())]))
                return logits

            logits = warm()
            plain = []
            for _ in range(9):
                token = int(runner.vocabulary[int(logits.argmax())])
                plain.append(token)
                logits = runner.decode(token)

            logits = warm()
            pending = int(runner.vocabulary[int(logits.argmax())])
            speculative = []
            while len(speculative) < 8:
                committed, _, _ = greedy_round(runner, drafter, pending)
                speculative.extend(committed)
                pending = committed[-1]
            self.assertEqual(speculative[:8], plain[1:9])
            drafter.release()
        finally:
            runner.release()


if __name__ == "__main__":
    unittest.main()
