# Overview of Remote File Readers

## Understanding the two `dap.ceda.ac.uk` URL types

You can subset a file (with PyDAP, for example) using OpenDAP, from the `/dodsC/` endpoint:

https://dap.ceda.ac.uk/thredds/dodsC/../file.nc

To download a file (raw HTTP), you use the `/fileServer/` endpoint:

https://dap.ceda.ac.uk/thredds/fileServer/../file.nc

## Setting up credentials file

Create a file within this directory, called `.env`:

```
CEDA_USERNAME="your_username"
CEDA_PASSWORD="your_password"
```

This is flagged in the `.gitignore` file to make sure it doesn't get 
committed to the Git repostiory.
