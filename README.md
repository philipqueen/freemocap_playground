## Installation

### Download repo and dependencies
1. Go to directory you want the repo installed
2. run `git clone https://github.com/philipqueen/freemocap_playground.git dlc_to_3d`
3. run `git clone https://github.com/freemocap/freemocap.git`
4. run `git clone https://github.com/aaroncherian/skellymodels.git`

### Setup environment 
1. run `cd dlc_to_3d`
2. run `git checkout philip/bs` (if that doesn't work, try `git checkout origin/philip/bs`)
3. run `uv venv --python 3.10`
4. run `source .venv/bin/activate`
5. run `cd ../freemocap`
6. run `uv pip install -e.`
7. run `cd ../skellymodels`
8. run `uv pip install -e.`
9. run `cd ../dlc_to_3d`

