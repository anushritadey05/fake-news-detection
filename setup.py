from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="fake-news-detection",
    version="1.0.0",
    author="FakeDetect AI",
    description="Fake News Detection using Machine Learning and NLP",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "flask>=2.3.3",
        "scikit-learn>=1.3.0",
        "pandas>=2.0.3",
        "numpy>=1.24.3",
        "nltk>=3.8.1",
        "matplotlib>=3.7.2",
        "seaborn>=0.12.2",
        "joblib>=1.3.2",
        "python-dotenv>=1.0.0",
        "Werkzeug>=2.3.7",
    ],
    extras_require={
        "dev": ["pytest>=7.4.0"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
