from setuptools import setup, find_packages

setup(
    name="tribrain",
    version="1.0.0",
    description="TriBrain Multi-Agent AI Orchestration System",
    author="Google DeepMind Team",
    packages=find_packages(),
    py_modules=["main", "orchestrator"],
    install_requires=[
        "tiktoken>=0.7.0",
        "rich>=13.7.1",
        "python-dotenv>=1.0.1",
        "openai>=1.30.1",
        "httpx>=0.27.0"
    ],
    entry_points={
        "console_scripts": [
            "ML=main:main_entry"
        ]
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
)
