"""Run the offline examples in separate processes, skipping optional integrations if absent."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ("basic_graph.py", "human_approval.py", "async_graph.py", "parallel_graph.py")
INTEGRATIONS = ("smartlangchain_rag.py", "tool_graph.py")


def main():
    available = importlib.util.find_spec("smartlangchain") is not None
    examples = EXAMPLES + (INTEGRATIONS if available else ())
    if not available:
        print("未安装 smartLangChain：跳过 RAG 和工具集成示例。", flush=True)
    # Do not pass smartLangChain service configuration to the example processes.
    env = {key: value for key, value in os.environ.items() if not key.startswith("SMARTLANGCHAIN_")}
    for name in examples:
        print(f"\n运行示例：{name}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "examples" / name)], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
