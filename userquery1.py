import os
from urllib.parse import urlparse
import requests
import json
from base64 import b64encode

import xarray as xr

THREDDS_DAP_BASE_URL = "https://dap.ceda.ac.uk/thredds/dodsC"
PYDAP_BASE_URL = "https://dap.ceda.ac.uk"


print("""[INFO] Requirements: 
requests
xarray
""")


def get_ceda_access_token(refresh=False):
    "Retrieves a CEDA access token from the CEDA API."
    url = "https://services.ceda.ac.uk/api/token/create/"

    # Return existing token if available and not refreshing
    if not refresh and "CEDA_TOKEN" in os.environ:
        return os.environ["CEDA_TOKEN"]

    # Ensure we have a username and password
    username = os.environ.get("CEDA_USERNAME", "") or input("Tell me your CEDA username: ")
    password = os.environ.get("CEDA_PASSWORD", "") or input("Tell me your password: ")

    basic_token = b64encode(f"{username}:{password}".encode('utf-8')).decode("ascii")
    headers = {"Authorization": f'Basic {basic_token}'}
    response = requests.request("POST", url, headers=headers)

    # If successful, this will return a JSON response containing the token
    response_data = json.loads(response.text)
    
    if response.status_code == 200:
        token = response_data["access_token"]
    else:
        raise Exception("Could not get access token!")
    
    os.environ["CEDA_TOKEN"] = token
    return token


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
    

# Remotely access a NetCDF file
fpath = "/badc/evoflood/data/Downscaled_CMIP6_Climate_Data/tas/SSP245/Global_tas_Downscaled_CESM2_2015-2100_ssp245_compressed.nc"
ds = load_remote_dataset_xarray(fpath)

# Define subset
subset = ds.sel(lat=slice(-30, 30), lon=slice(80, 100), time=slice("2015-01-01", "2016-01-01"))

# Data will be retrieved when you actually need to access the arrays - e.g. calculate a mean or visualise
subset_mean = float(subset.tas.mean())
print(f"[INFO] Mean of subset: {subset_mean}")
print("[INFO] Successfully loaded remote dataset with xarray.\n")



