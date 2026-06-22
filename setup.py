from setuptools import setup, find_packages

setup(
    name="ml-cli",
    version="3.0.0",
    description="ML CLI — Multi-Agent AI Orchestrator: runs independent LLM agents in parallel from your terminal",
    packages=find_packages(),
    py_modules=["main", "orchestrator"],
    install_requires=[
        # Pure-Python only — installs with no compiler (works on Termux/Android).
        "rich>=13.7.1",
        "python-dotenv>=1.0.1",
        "httpx>=0.27.0",
    ],
    extras_require={
        # Exact token counts for cost display (heavy Rust build; optional).
        # Install with:  pip install -e ".[tokens]"
        "tokens": ["tiktoken>=0.7.0"],
    },
    entry_points={
        "console_scripts": [
            # Both names registered so `ml` and `ML` work from any directory,
            # on Windows (case-insensitive) and Linux/macOS (case-sensitive).
            "ml=main:main_entry",
            "ML=main:main_entry",
        ]
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
)
