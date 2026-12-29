# Modified to use the new project name.
from setuptools import setup, find_packages

setup(
    name='DNN_prunning_and_quantization',
    version='0.1',
    packages=find_packages(),
    install_requires=[
        'torch',
        'torchvision',
        'numpy',
        'pandas',
        'matplotlib',
        'scikit-learn',
        'pyyaml',
    ],
)
