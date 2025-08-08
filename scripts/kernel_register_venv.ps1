.\venv\Scripts\activate
pip install --upgrade --force-reinstall jupyter jupyter_server notebook ipykernel
python -m ipykernel install --user --name myenv --display-name "jupyter-venv"
