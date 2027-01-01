import io
import json
import os
import pickle
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import main
from pipeline import MLPipeline
from schemas import ModelTrainRequest, PredictSingleRequest, PreprocessRequest, SelectModelRequest


class TestMLPipelineEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.pipe = MLPipeline()

    def test_classification_full_flow_with_mixed_types_and_nulls(self) -> None:
        csv_content = (
            "age,city,income,purchased\n"
            "25,Paris,50000,Yes\n"
            "30,London,60000,No\n"
            ",Paris,55000,Yes\n"
            "40,Berlin,80000,Yes\n"
            "22,London,42000,No\n"
            "35,Berlin,70000,Yes\n"
            "28,Paris,52000,No\n"
            "45,London,90000,Yes\n"
            "33,Berlin,65000,No\n"
            "38,Paris,75000,Yes\n"
            "29,London,58000,No\n"
            "41,Berlin,82000,Yes\n"
            "26,Paris,49000,No\n"
            "36,London,72000,Yes\n"
        ).encode("utf-8")

        upload_res = self.pipe.load_csv_bytes(csv_content, "customers.csv")
        self.assertEqual(upload_res["status"], 1)
        self.assertEqual(upload_res["summary"]["rows"], 14)

        eda = self.pipe.get_analysis_summary()
        self.assertEqual(eda["overview"]["total_missing"], 1)
        self.assertEqual(eda["overview"]["numeric_count"], 2)
        self.assertEqual(eda["overview"]["categorical_count"], 2)

        # Clean nulls -> one-hot city -> label-encode target
        self.pipe.apply_preprocess({"age": True}, "fillna_mean")
        self.pipe.apply_preprocess({"city": True}, "onehotencode")
        self.pipe.apply_preprocess({"purchased": True}, "labelencode")

        null_str = self.pipe.get_null_str()
        self.assertEqual(null_str["null"], 0)
        self.assertEqual(null_str["str"], 0)

        train_res = self.pipe.model_build("Classification", "randomforest", 75, "purchased")
        self.assertEqual(train_res["status"], "positive")
        self.assertIn("accuracy", train_res)

        ft_res = self.pipe.finetune_model()
        self.assertEqual(ft_res["status"], "positive")
        self.assertEqual(len(ft_res["scores"]), 2)

        sel_res = self.pipe.select_model("grid")
        self.assertEqual(sel_res["selected_variant"], "grid")

        # Pickle export
        bundle = pickle.loads(self.pipe.get_pickle_bytes())
        self.assertEqual(bundle["variant"], "grid")
        self.assertEqual(bundle["target_column"], "purchased")

        # Prediction schema & single inference using raw feature names
        schema = self.pipe.get_prediction_data()
        self.assertEqual(set(schema["used_columns"]), {"age", "city", "income"})
        pred = self.pipe.predict_single({"age": 39, "city": "Paris", "income": 78000})
        self.assertIn(pred["prediction"], {"Yes", "No"})
        self.assertIsInstance(pred["probabilities"], list)

        # Batch prediction
        batch_csv = b"age,city,income\n24,London,45000\n42,Berlin,85000\n"
        batch_res = self.pipe.predict_batch_csv(batch_csv)
        self.assertEqual(batch_res["rows"], 2)
        self.assertEqual(len(batch_res["records"]), 2)

    def test_regression_sample_and_finetune_flow(self) -> None:
        sample = self.pipe.load_sample_dataset("diabetes")
        self.assertGreater(sample["summary"]["rows"], 100)

        self.pipe.apply_preprocess({"age": True, "bmi": True}, "standard_scale")
        res = self.pipe.model_build("Regression", "ridge", 80, "target")
        self.assertEqual(res["status"], "positive")
        self.assertIn("R2score", res)
        self.assertIn("MSE", res)

        ft = self.pipe.finetune_model()
        self.assertEqual(ft["status"], "positive")
        self.pipe.select_model("random")

        schema = self.pipe.get_prediction_data()
        defaults = {f["name"]: f["default_value"] for f in schema["input_fields"]}
        pred = self.pipe.predict_single(defaults)
        self.assertIsInstance(pred["prediction"], float)

    def test_fastapi_endpoint_handlers(self) -> None:
        main.pipeline.reset_all()
        self.assertTrue(main.test())
        main.load_sample("iris")
        main.preprocess(PreprocessRequest(col={"species": True}, prepros="labelencode"))
        res = main.model_build(
            ModelTrainRequest(problem="Classification", algorithem="logistic", splitvalue=80, target="species")
        )
        self.assertEqual(res["status"], "positive")
        ft = main.finetune_model()
        self.assertEqual(ft["status"], "positive")
        main.select_model(SelectModelRequest(variant="grid"))
        schema = main.fetch_prediction_data()
        defaults = {f["name"]: f["default_value"] for f in schema["input_fields"]}
        pred = main.predict_single(PredictSingleRequest(features=defaults))
        self.assertIn(pred["prediction"], {"setosa", "versicolor", "virginica"})
        json.dumps(pred)


if __name__ == "__main__":
    unittest.main()
