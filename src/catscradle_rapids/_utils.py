import pandas as pd

def get_colors(adata, cell_type_key = "leiden"):
    """Given an anndata object and key for cell type information,
    returns a dataframe with colors for those cell types as specified in
    anndata.uns.

    Parameters
    ----------
    adata : anndata 
        Anndata object with cell type information in adata.obsp[cellTypeKey].
    cell_type_key : str
        Key where cell type information is stored in adata.obs. Defaults to "leiden".
    
    Returns
    -------
    pd.DataFrame
        pandas dataframe where the index is the cell types and
        the column "color" colors to use for those cell types 
    """
    colors = pd.DataFrame(adata.uns[cell_type_key  + "_colors"])
    colors.index = adata.obs[cell_type_key].cat.categories
    colors.columns = ["color"]
    return(colors)

def get_binarised_matrix(adata, layer = "counts", cutoff = 0):
    """Given an anndata object returns a sparse matrix with binarised count data.

    Parameters
    ----------
    adata : anndata 
        Anndata object.
    layer : str
        Key to specify which layer of adata.layers to binarise.
        Defaults to "counts". 
    cutoff : float
        Cutoff for binarisation. Defaults to 0.
    
    Returns
    -------
    sparse matrix
    """
    
    mat = adata.layers[layer].copy()
    mat.data[mat.data > cutoff] = 1
    return(mat)
