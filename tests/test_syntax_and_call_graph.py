import ast
import glob
import os
import unittest


class TestCallGraphAndAsyncSignatures(unittest.TestCase):

    def setUp(self):
        self.root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    def test_all_python_files_syntax(self):
        py_files = glob.glob(os.path.join(self.root_dir, "app/**/*.py"), recursive=True)
        py_files += glob.glob(os.path.join(self.root_dir, "tests/**/*.py"), recursive=True)
        self.assertTrue(len(py_files) > 0, "No python files found")

        for file_path in py_files:
            with self.subTest(file=file_path):
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                try:
                    tree = ast.parse(content, filename=file_path)
                    self.assertIsNotNone(tree)
                except SyntaxError as e:
                    self.fail(f"Syntax error in {file_path}: {e}")

    def test_async_function_definitions(self):
        target_functions = {
            "app/services/ai_service.py": ["generate_ai_response"],
            "app/services/assistant_service.py": ["generate_assistant_response"],
            "app/services/chat_service.py": ["generate_chat_response"],
            "app/services/outfit_service.py": ["generate_outfit_response"],
            "app/services/color_service.py": ["generate_color_match_response"],
            "app/services/recommendation_service.py": ["generate_recommendation_response"],
            "app/api/v1/routes/chat.py": ["chat"],
            "app/api/v1/routes/outfit.py": ["outfit"],
            "app/api/v1/routes/color.py": ["color_match"],
            "app/api/v1/routes/recommendation.py": ["recommendation"],
        }

        for rel_path, expected_async_funcs in target_functions.items():
            full_path = os.path.join(self.root_dir, rel_path.replace("/", os.sep))
            with open(full_path, "r", encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=full_path)

            found_async_funcs = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.AsyncFunctionDef):
                    found_async_funcs.add(node.name)

            for expected in expected_async_funcs:
                with self.subTest(file=rel_path, function=expected):
                    self.assertIn(
                        expected,
                        found_async_funcs,
                        f"Expected {expected} in {rel_path} to be defined as 'async def'"
                    )

    def test_all_call_sites_are_awaited(self):
        async_pipeline_functions = {
            "generate_ai_response",
            "generate_assistant_response",
            "generate_chat_response",
            "generate_outfit_response",
            "generate_color_match_response",
            "generate_recommendation_response",
        }

        py_files = glob.glob(os.path.join(self.root_dir, "app/**/*.py"), recursive=True)

        class AwaitCallChecker(ast.NodeVisitor):
            def __init__(self, filename):
                self.filename = filename
                self.errors = []

            def visit_Call(self, node):
                func_name = None
                if isinstance(node.func, ast.Name):
                    func_name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    func_name = node.func.attr

                if func_name in async_pipeline_functions:
                    # Verify parent in AST is an Await node
                    # We check if this call is wrapped in an Await
                    parent = getattr(node, "_parent", None)
                    if not isinstance(parent, ast.Await):
                        self.errors.append(
                            f"{self.filename}:{node.lineno} - Call to '{func_name}' is NOT awaited!"
                        )

                self.generic_visit(node)

        for file_path in py_files:
            with open(file_path, "r", encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=file_path)

            # Add parent pointers to all nodes
            for parent in ast.walk(tree):
                for child in ast.iter_child_nodes(parent):
                    child._parent = parent

            checker = AwaitCallChecker(file_path)
            checker.visit(tree)

            self.assertEqual(
                checker.errors,
                [],
                f"Found un-awaited async calls in {file_path}: {checker.errors}"
            )


if __name__ == "__main__":
    unittest.main()
