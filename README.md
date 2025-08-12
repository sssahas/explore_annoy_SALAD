## If Annoy installation is problematic

pip uninstall -y annoy
pip cache purge

export CC=gcc
export CXX=g++
export LDFLAGS="-Wl,-rpath,/lib64"

pip install --no-binary=annoy --no-cache-dir --no-build-isolation --force-reinstall annoy -v
