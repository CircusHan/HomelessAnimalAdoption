"""Public notebook routing and downloadable Jupyter document checks."""
import ast
import json
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


class NotebookRoutingTests(unittest.TestCase):
    def app(self, page=None):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30)
        if page is not None:
            app.query_params["page"] = page
        return app.run()

    def assert_healthy(self, app):
        self.assertEqual(len(app.exception), 0, [e.message for e in app.exception])

    def test_default_route_keeps_existing_website(self):
        app = self.app()
        self.assert_healthy(app)
        self.assertEqual(len(app.get("iframe")), 1)

    def test_unknown_route_keeps_existing_website(self):
        app = self.app("unknown-page")
        self.assert_healthy(app)
        self.assertEqual(len(app.get("iframe")), 1)

    def test_notebook_query_opens_analysis_directly(self):
        app = self.app("notebook")
        self.assert_healthy(app)
        self.assertEqual(len(app.get("iframe")), 0)
        self.assertTrue(any("데이터" in element.value for element in app.title))
        self.assertGreater(len(app.dataframe), 0)
        metrics = {item.label: item.value for item in app.metric}
        self.assertEqual(metrics["전체 원자료"], "285,777건")
        self.assertEqual(metrics["시간 분석 적격"], "250,225건")
        self.assertEqual(metrics["시간 분석 제외"], "35,552건")

    def test_cohort_feature_and_sample_size_controls_remain_usable(self):
        app = self.app("notebook")
        self.assert_healthy(app)
        for key, value in [
            ("category_cohort", "eligible"),
            ("category_feature", "breed"),
            ("numeric_cohort", "eligible"),
            ("numeric_feature", "duration_days"),
            ("association_feature", "sido"),
        ]:
            app.selectbox(key=key).select(value).run()
            self.assert_healthy(app)
        app.select_slider[0].set_value(1000).run()
        self.assert_healthy(app)
        comparison_tables = [item.value for item in app.dataframe
                             if {"값", "전체 건수", "입양 상태 비율"} <= set(item.value.columns)]
        self.assertEqual(len(comparison_tables), 1)
        self.assertTrue((comparison_tables[0]["전체 건수"] >= 1000).all())


class DownloadableNotebookTests(unittest.TestCase):
    def test_export_is_valid_executable_jupyter_document(self):
        from web.science_notebook import build_notebook, load_report

        report = load_report()
        document = json.loads(build_notebook(report))
        self.assertEqual(document["nbformat"], 4)
        self.assertIsInstance(document["nbformat_minor"], int)
        self.assertEqual(document["metadata"]["kernelspec"]["language"], "python")
        self.assertTrue(any(cell["cell_type"] == "markdown" for cell in document["cells"]))
        code_cells = [cell for cell in document["cells"] if cell["cell_type"] == "code"]
        self.assertGreater(len(code_cells), 1)
        for index, cell in enumerate(code_cells):
            source = cell["source"]
            source = "".join(source) if isinstance(source, list) else source
            compile(source, f"notebook-cell-{index}", "exec")
            self.assertIsNone(cell["execution_count"])
            self.assertEqual(cell["outputs"], [])

        # The downloadable file embeds the same public aggregate snapshot; it
        # must not depend on a machine-local source file or fetch a newer copy.
        first_source = "".join(code_cells[0]["source"])
        assignments = [node for node in ast.parse(first_source).body
                       if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == "report"
                               for target in node.targets)]
        self.assertEqual(len(assignments), 1)
        embedded = assignments[0].value
        self.assertIsInstance(embedded, ast.Call)
        self.assertEqual(json.loads(ast.literal_eval(embedded.args[0])), report)


if __name__ == "__main__":
    unittest.main()
