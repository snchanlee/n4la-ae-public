"""The replay guard must accept pinned local HF namespaces, reject substitutes."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


PATH = Path(__file__).resolve().parents[1]/'runtime_paper/scripts/spr_single_gpu_acceleration.py'


class ReplayIdentityTests(unittest.TestCase):
    def collect(self, module, name='NemotronHForCausalLM', block_name='NemotronHBlock'):
        spec=importlib.util.spec_from_file_location('replay_identity_test',PATH)
        replay=importlib.util.module_from_spec(spec);spec.loader.exec_module(replay)
        block=type(block_name,(),{'forward':lambda self,x:x})()
        model=type(name,(),{'__module__':module,'training':False,
            'forward':lambda self,x:x,'get_submodule':lambda self,n:[block]})()
        def original(model,tok,names,max_chunks=8,hess_act_quant=None,routing_aware_fused_moe=False):
            return 'unchanged collector'
        pruner=SimpleNamespace(_collect_block_hessian=original,_layer_set_dense=lambda *a:None)
        with patch.dict(sys.modules,{'torch':SimpleNamespace()}):
            audit=replay.install_nemo_hessian_replay(pruner)
            result=pruner._collect_block_hessian(model,None,['backbone.layers.0.mixer.in_proj'])
        self.assertEqual(result,'unchanged collector')
        self.assertEqual(len(audit['calls']),1)
        self.assertNotIn('forward',model.__dict__)
        self.assertNotIn('forward',block.__dict__)

    def test_local_snapshot_namespace(self):
        self.collect('transformers_modules._6efb4a2a.f06245fa.modeling_nemotron_h')

    def test_original_repo_namespace(self):
        self.collect('transformers_modules.nvidia.modeling_nemotron_h')

    def test_builtin_replacement_rejected(self):
        with self.assertRaises(AssertionError):
            self.collect('transformers.models.nemotron_h.modeling_nemotron_h')

    def test_wrong_model_class_rejected(self):
        with self.assertRaises(AssertionError):
            self.collect('transformers_modules.pinned.modeling_other','DifferentForCausalLM')

    def test_wrong_block_rejected(self):
        with self.assertRaises(AssertionError):
            self.collect('transformers_modules.pinned.modeling_nemotron_h',block_name='DifferentBlock')


if __name__=='__main__':
    unittest.main()
