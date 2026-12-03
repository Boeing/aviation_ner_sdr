"""Regression tests for entity parsing without loading model weights."""
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


class EntityParsingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source_dir = Path(__file__).resolve().parents[1] / "src" / "aviation_ner_sdr"
        spec = importlib.util.spec_from_file_location(
            "run_newnerzero_under_test", source_dir / "run_newnerzero.py"
        )
        module = importlib.util.module_from_spec(spec)
        gliner_stub = types.ModuleType("gliner")
        gliner_stub.GLiNER = object
        with patch.dict(sys.modules, {"gliner": gliner_stub}):
            with patch.object(sys, "path", [str(source_dir)] + sys.path):
                spec.loader.exec_module(module)
        cls.tagger_class = module.NERTagging

    def setUp(self):
        # Parsing does not use the model; bypass its expensive constructor.
        self.tagger = self.tagger_class.__new__(self.tagger_class)

    def test_begin_tags_without_global_labeler(self):
        self.assertEqual(
            self.tagger.parse_out_labels_to_dict(
                [("engine", "b-prod"), ("failure", "b-pcon")]
            ),
            {"prod": ["engine"], "pcon": ["failure"]},
        )

    def test_leading_inside_tag_without_global_labeler(self):
        self.assertEqual(
            self.tagger.parse_out_labels_to_dict([("engine", "i-prod")]),
            {"prod": ["engine"]},
        )

    def test_multi_token_entity_terminated_by_outside_tag(self):
        self.assertEqual(
            self.tagger.parse_out_labels_to_dict(
                [("fuel", "b-prod"), ("pump", "i-prod"), ("failed", "O")]
            ),
            {"prod": ["fuel pump"]},
        )

    def test_empty_input(self):
        self.assertEqual(self.tagger.parse_out_labels_to_dict([]), {})

    def test_inside_tag_of_different_type_starts_new_entity(self):
        self.assertEqual(
            self.tagger.parse_out_labels_to_dict(
                [("left", "b-loc"), ("engine", "i-prod"), ("pump", "i-prod")]
            ),
            {"loc": ["left"], "prod": ["engine pump"]},
        )


def _load_with_stubs(filename, module_name):
    source_dir = Path(__file__).resolve().parents[1] / "src" / "aviation_ner_sdr"
    spec = importlib.util.spec_from_file_location(module_name, source_dir / filename)
    module = importlib.util.module_from_spec(spec)
    gliner_stub = types.ModuleType("gliner")
    gliner_stub.GLiNER = object
    nervaluate_stub = types.ModuleType("nervaluate")
    nervaluate_stub.Evaluator = object
    stubs = {"gliner": gliner_stub, "nervaluate": nervaluate_stub, "pandas": types.ModuleType("pandas")}
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


class MergeEntitiesTests(unittest.TestCase):
    def test_merges_adjacent_same_label_using_passed_text(self):
        inference = _load_with_stubs("inference.py", "inference_under_test")
        text = "FUEL PUMP FAILED"
        entities = [
            {"start": 0, "end": 4, "text": "FUEL", "label": "b-prod"},
            {"start": 5, "end": 9, "text": "PUMP", "label": "b-prod"},
            {"start": 10, "end": 16, "text": "FAILED", "label": "b-pcon"},
        ]
        merged = inference.merge_entities(entities, text)
        self.assertEqual([e["text"] for e in merged], ["FUEL PUMP", "FAILED"])


class NervaluateTagTests(unittest.TestCase):
    def test_tags_normalized_for_nervaluate(self):
        evaluation = _load_with_stubs("evaluation_safety.py", "evaluation_under_test")
        self.assertEqual(
            [evaluation.to_nervaluate_tag(t) for t in ["o", "O", "b-prod", "i-pcon", "B-loc"]],
            ["O", "O", "B-prod", "I-pcon", "B-loc"],
        )


if __name__ == "__main__":
    unittest.main()
