"""Focused resource/synthesis regression tests. Public fixtures only."""
import unittest
from unittest.mock import patch
from vincent.vri.arch_invention import ArchGraphSpec, ArchNodeSpec, ArchitectureInventionEngine, ARCH_PRIMITIVE_OPS
from vincent.vri.synthesis import AlgorithmSynthesisEngine
from vincent.factory import ArchitectureCompiler, CurriculumEngine
from vincent.factory.orchestrator import UnifiedTrainingOrchestrator, TrainingConfig
from vincent.factory.contracts import ResourceBudget, model_state_digest

class ResourceGuardTests(unittest.TestCase):
    def test_analytic_parameter_count_all_primitives(self):
        engine=ArchitectureInventionEngine()
        for op in ARCH_PRIMITIVE_OPS:
            graph=ArchGraphSpec(op,op,32,(ArchNodeSpec("out",op,16,("INPUT",)),),"out")
            expected=engine.compile_module(graph).parameter_count()
            with patch.object(engine,"compile_module",side_effect=AssertionError("must not allocate")):
                self.assertEqual(engine.estimate_graph_resources(graph)["parameters"],expected)
    def test_preallocation_bound_and_source_identity(self):
        engine=ArchitectureInventionEngine()
        graph=ArchGraphSpec("x","x",32,(ArchNodeSpec("x","content_slot_memory",16,("INPUT",),{"slots":10**9}),),"x")
        synth=AlgorithmSynthesisEngine(arch_engine=engine)
        with patch.object(engine,"compile_module",side_effect=AssertionError("unsafe allocation")):
            result=synth.synthesize_and_validate(graph)
        self.assertFalse(result.validation.passed)
        self.assertIn("preallocation_resource_budget_exceeded",result.validation.rejection_reasons)
        small=ArchGraphSpec("y","y",32,(ArchNodeSpec("x","linear_bottleneck",16,("INPUT",)),),"x")
        result=synth.synthesize_and_validate(small,custom_source_override="def benign(): return 0\n")
        self.assertFalse(result.validation.passed)
        self.assertIn("source_not_compiler_output",result.validation.rejection_reasons)
    def test_budget_shortened_steps_not_fabricated(self):
        compiler=ArchitectureCompiler()
        m,_=compiler.compile(compiler.registry.get_template("vincent-factory-synthetic-tiny"),seed=17)
        tasks=CurriculumEngine(master_seed=17).build_split_panel(["logic"],split="train",per_domain=8)
        trainer=UnifiedTrainingOrchestrator(ResourceBudget(max_training_tokens=1))
        p=model_state_digest(m)
        new,receipt=trainer.train_candidate(m,tasks,TrainingConfig(steps=4,batch_size=4))
        self.assertEqual(receipt.steps_completed,0)
        self.assertEqual(receipt.tokens_processed,0)
        self.assertEqual(model_state_digest(new),p)
    def test_duplicate_does_not_return_wrong_model(self):
        compiler=ArchitectureCompiler()
        m,_=compiler.compile(compiler.registry.get_template("vincent-factory-synthetic-tiny"),seed=17)
        tasks=CurriculumEngine(master_seed=17).build_split_panel(["logic"],split="train",per_domain=8)
        trainer=UnifiedTrainingOrchestrator()
        cfg=TrainingConfig(steps=1,batch_size=4)
        trainer.train_candidate(m,tasks,cfg)
        with self.assertRaises(ValueError):
            trainer.train_candidate(m,tasks,cfg,allow_dedup_cache=True)

if __name__=="__main__":
    unittest.main()
