import fsspec
import pyfive


def remote_load_pyfive(with_auth=False):
    "Tests reading a remote dataset with pyfive using fsspec."
    fs = fsspec.filesystem("https")
    server_url = "https://dap.ceda.ac.uk"

    if with_auth:
        filename = "/badc/ukcp18/data/land-cpm/uk/5km/rcp85/01/pr/mon/latest/pr_rcp85_land-cpm_uk_5km_01_mon_200012-202011.nc"
        varname = "pr"
        middleware_params = {}
    else:
        filename = "/neodc/esacci/sea_surface_salinity/data/v05.5/GLOBALv5.5/7days/2023/ESACCI-SEASURFACESALINITY-L4-SSS-GLOBAL-MERGED_OI_7DAY_RUNNINGMEAN_DAILY_0.25deg-20230101-fv5.5.nc"
        varname = "sss"
        middleware_params = {}

    myfile = fs.open(server_url + filename, 'rb', **middleware_params)

    with pyfive.File(myfile, 'r') as f:
        dset = f[varname]

    print(f"{dset.name =}")
    print(f"{dset.shape =}")