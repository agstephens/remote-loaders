import os
from urllib.parse import urlparse
import requests
import json
import getpass
from base64 import b64encode
from dotenv import load_dotenv

from netCDF4 import Dataset as ncDataset
import xarray as xr
import pyfive
import fsspec
import cf 
import iris

print("[INFO] Loading environment variables from .env file (if present).")
load_dotenv()

THREDDS_DAP_BASE_URL = "https://dap.ceda.ac.uk/thredds/dodsC"
FILESERVER_BASE_URL = "https://dap.ceda.ac.uk/thredds/fileServer"
FILESERVER_BASE_ALIAS = "https://dap.ceda.ac.uk"

print("[INFO] Requirements:")
with open("requirements.txt") as req_file:
    print(req_file.read())

print("""Slack chat:   

ag on Oct 14th at 3:01 PM:
Hi william,
I note that https://dap.ceda.ac.uk is a shorthand alias to https://dap.ceda.ac.uk/thredds/fileServer. 
They both work identically.

william on Oct 14th at 4:45 PM:
@ag,Yep. In fact, https://dap.ceda.ac.uk/thredds/fileServer is just a backwards compatibility endpoint 
which redirects to https://dap.ceda.ac.uk/whatever/file.txt
There's actually just an Nginx server which exposes paths in the archive directly. You can even browse it:
 https://dap.ceda.ac.uk/
So, THREDDS is only in play for dodsC endpoints. Nginx handles HTTP download with 2 possible routes to 
the same file download endpoints. I wouldn't personally ever both using /thredds/fileServer
      """)


def get_ceda_access_token(refresh=False):
    "Retrieves a CEDA access token from the CEDA API."
    url = "https://services.ceda.ac.uk/api/token/create/"

    # Return existing token if available and not refreshing
    if not refresh and "CEDA_TOKEN" in os.environ:
        print("[INFO] Using existing CEDA token.")
        return os.environ["CEDA_TOKEN"]

    # Ensure we have a username and password
    username = os.environ.get("CEDA_USERNAME", "") or input("Tell me your CEDA username: ")
    password = os.environ.get("CEDA_PASSWORD", "") or getpass.getpass("Tell me your password [HIDDEN]: ")

    basic_token = b64encode(f"{username}:{password}".encode('utf-8')).decode("ascii")
    headers = {"Authorization": f'Basic {basic_token}'}
    response = requests.request("POST", url, headers=headers)

    # If successful, this will return a JSON response containing the token
    response_data = json.loads(response.text)
    
    if response.status_code == 200:
        print("[INFO] Successfully retrieved CEDA token.")
        token = response_data["access_token"]
    else:
        raise Exception("Could not get access token!")
    
    os.environ["CEDA_TOKEN"] = token
    return token


def load_remote_dataset_nc(fpath):
    url = f"{FILESERVER_BASE_ALIAS}/{fpath}"
    token = get_ceda_access_token()
    headers = {"Authorization": f'Bearer {token}'}
    response = requests.request("GET", url, headers=headers, stream=True)

    filename = os.path.basename(urlparse(url).path)
    dataset = ncDataset(filename, memory=response.content)
    return dataset


def load_remote_dataset_xarray(fpath, auth=True):
    print("[INFO] Changing 'https' to 'dap2' in the URL for pydap2 engine - to switch off warning.")
    dap_url = THREDDS_DAP_BASE_URL.replace("https", "dap2")
    url = f"{dap_url}/{fpath}"


    if not auth:
        ds = xr.open_dataset(url, engine="pydap")
    else:
        token = get_ceda_access_token()
        headers = {"Authorization": f'Bearer {token}'}
        session = requests.Session()
        session.headers.update(headers)
        ds = xr.open_dataset(url, engine="pydap", session=session)

    return ds


def remote_load_pyfive(fpath, auth=False):
    "Tests reading a remote dataset with pyfive using fsspec."
    fs = fsspec.filesystem("https")
    server_url = "https://dap.ceda.ac.uk"

    if auth:
        token = get_ceda_access_token()
        middleware_params = {"headers": {"Authorization": f"Bearer {token}"}}
    else:
        middleware_params = {}

    url = f"{server_url}{fpath}"
    myfile = fs.open(url, 'rb', **middleware_params)

    data = pyfive.File(myfile, 'r')
    return data


def load_remote_dataset_cf(fpath):
    "CFpython currently does not support OPeNDAP with authentication."
    url = f"{THREDDS_DAP_BASE_URL}{fpath}"
    fl = cf.read(url)
    return fl


def test_remote_load_nc():
    "Tests reading a remote dataset with netCDF4 using CEDA Auth Token."
    fpath = "/badc/rapid/data/Hoskins_Rapid1_Round2/xcth/sice.winter.1986.nc"
    print(f"[INFO] Testing loading remote dataset as NetCDF from: {fpath}")
    ds = load_remote_dataset_nc(fpath)

    assert isinstance(ds, ncDataset)
    assert "iceconc" in ds.variables
    print("[INFO] Successfully loaded remote dataset with netCDF4.\n") 


def test_remote_load_xarray(with_auth=False):
    "Tests reading a remote dataset with xarray using CEDA Auth Token."
    if with_auth:
        fpath = "/badc/ukcp18/data/land-cpm/uk/5km/rcp85/01/pr/mon/latest/pr_rcp85_land-cpm_uk_5km_01_mon_200012-202011.nc"
    else:
        fpath = "/badc/rapid/data/Hoskins_Rapid1_Round2/xcth/sice.winter.1986.nc"

    print(f"[INFO] Testing loading remote dataset as xarray from: {fpath} (auth={with_auth})")
    ds = load_remote_dataset_xarray(fpath, auth=with_auth)
    assert isinstance(ds, xr.Dataset)

    if with_auth:
        assert "pr" in ds.variables
    else:
        assert "iceconc" in ds.variables

    print("[INFO] Successfully loaded remote dataset with xarray.\n")


def test_remote_load_pyfive(with_auth=False):
    "Tests reading a remote dataset with pyfive using CEDA Auth Token."
    if with_auth:
        fpath = "/badc/ukcp18/data/land-cpm/uk/5km/rcp85/01/pr/mon/latest/pr_rcp85_land-cpm_uk_5km_01_mon_200012-202011.nc"
        var_id = "pr"
    else:
        fpath = "/neodc/esacci/sea_surface_salinity/data/v05.5/GLOBALv5.5/7days/2023/ESACCI-SEASURFACESALINITY-L4-SSS-GLOBAL-MERGED_OI_7DAY_RUNNINGMEAN_DAILY_0.25deg-20230101-fv5.5.nc"
        var_id = "sss"

    print(f"[INFO] Testing loading remote dataset as xarray from: {fpath} (auth={with_auth})")
    ds = remote_load_pyfive(fpath, auth=with_auth)
    assert isinstance(ds, pyfive.File)
    assert f"/{var_id}" in ds

    print("[INFO] Successfully loaded remote dataset with xarray.\n")


def test_remote_load_cf():
    "Tests reading an open remote dataset with cfpython."
    fpath = "/badc/rapid/data/Hoskins_Rapid1_Round2/xcth/sice.winter.1986.nc"
    fl = load_remote_dataset_cf(fpath)
    assert isinstance(fl, cf.fieldlist)
    print("[INFO] Successfully loaded remote dataset with cfpython.\n")

# TO-DO: Add iris test when we have a suitable dataset.

def run_tests():
    print("[INFO] Running tests for remote data loaders...\n")
    test_remote_load_nc()
    print("[INFO] Test 1 passed - netCDF4 remote load with CEDA Auth Token.\n---\n")

    test_remote_load_xarray(with_auth=False)
    print("[INFO] Test 2 passed - xarray remote load without authentication.\n---\n")

    test_remote_load_xarray(with_auth=True)
    print("[INFO] Test 3 passed - xarray remote load with CEDA Auth Token.\n---\n")

    test_remote_load_pyfive(with_auth=False)
    print("[INFO] Test 4 passed - pyfive remote load without authentication.\n---\n")

    test_remote_load_pyfive(with_auth=True)
    print("[INFO] Test 5 passed - pyfive remote load with CEDA Auth Token.\n---\n")

    try:
        test_remote_load_cf()
    except Exception as e:
        print("[WARNING] Test 6 failed - Could not load remote dataset with cfpython (EXPECTED)\n--\n")

    print("[INFO] 6 tests completed. 1 failed as expected.")


if __name__ == "__main__":
    run_tests()
