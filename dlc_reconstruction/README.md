## Installation

### Download repo and dependencies
1. Go to directory you want the repo installed
2. run `git clone https://github.com/philipqueen/freemocap_playground.git dlc_to_3d`
3. run `git clone https://github.com/freemocap/freemocap.git`
4. run `git clone https://github.com/aaroncherian/skellymodels.git`

### Setup environment 
1. run `cd dlc_to_3d`
2. run `uv venv --python 3.10`
3. run `source .venv/bin/activate`
4. run `cd ../freemocap`
5. run `uv pip install -e.`
6. run `cd ../skellymodels`
7. run `uv pip install -e.`
8. run `cd ../dlc_to_3d`

