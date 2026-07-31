import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import cupy
import igraph
import cupyx
import scipy
import seaborn as sns

#We traverse a graph 1 step by multiplying a matrix by itself. If we square the matrix we get all 2nd and 3rd degree neighbours, as we introduce self-loops at this point (even if the original graph didn't have these). If we raise it to any higher power we get all neighbours up to the nth degree due to these self-loops. We can then remove these self-loops at the end.
def get_extended_nbhds(adata, n, self = False, key = "extended_nbhds_"):
    """This function takes a nearest neighbour graph and a radius (n)
    and calculates a neighbour graph where all neighbours of degree <= n in the 
    original graph are considered first neighbours.

    Parameters
    ----------
    adata : anndata 
        anndata object with spatial connectivities in adata.obsp["spatial_connectivities"].
    n : int 
        the maximum degree to connect neighbours.
    self : bool
        whether to include self loops.
    key : str
        key for storing extended neighbourhood graph.
    
    Returns
    -------
    The anndata object is modified and extended neighbourhood graph is added
    to adata.obsp[key + str(n)]
    """
    key = key + str(n)
    extended_nbhds = adata.obsp["spatial_connectivities"].copy().__pow__(n)
    if not self:
        extended_nbhds.setdiag(0)
        extended_nbhds.eliminate_zeros()
    extended_nbhds[extended_nbhds > 1]  = 1
    adata.obsp[key] = extended_nbhds


def compute_nbhd_by_ct_matrix(adata,spatial_key, cell_type_key = "leiden"): 
    """This function computes a dataframe where neighbourhoods are rows and
    cell types are columns. The values in the dataframe indicate the
    number of cells of a given type within a neighbourhood.

    Parameters
    ----------
    adata : anndata 
        anndata object with spatial connectivities in adata.obsp[spatial_key],
        and cell type information in adata.obsp[cell_type_key]
    spatial_key : str
        key where spatial connectivities are stored in adata.obsp.
    cell_type_key : str
        key where cell type information is stored in adata.obs.
    
    Returns
    -------
    pd.DataFrame
        a pandas dataframe where neighbourhoods are rows and cell types are columns. 
    """
    spatial_graph = scipy.sparse.csr_matrix.tocoo(adata.obsp[spatial_key])
    nbhd_by_ct_matrix = pd.crosstab(adata.obs_names[spatial_graph.coords[0]],adata.obs[cell_type_key][spatial_graph.coords[1]])
    nbhd_by_ct_matrix = nbhd_by_ct_matrix.loc[adata.obs_names,:]
    return(nbhd_by_ct_matrix)


def compute_cell_types_per_cell_type_matrix(nbhd_by_ct_matrix,cell_types, 
                                             normalise = True):
    """ For each cell type, this function looks at the neighbourhoods
    around cells of that type and discovers the fractions (or numbers if 
    normalise = False) of those cells of each type.

    Parameters
    ----------
    nbhd_by_ct_matrix :  pd.DataFrame
        A pandas dataframe whose rows are neighbourhoods
        each denoted by the cell at their center, whose columns are
        cell types, and whose entries are counts.
    cell_types : list
        List of cell types
    normalise : bool
        Defaults to True
    
    Returns
    -------
    pd.DataFrame
        A square pandas dataframe whose rownames and colnames are the
    cell types.  Each row corresponds to neighbourhoods around all cells 
    of that type and the entries give the fractions of those neighbourhoods occupied by cells
    of each type. 
    """
    nbhd_by_ct_matrix["CT"] = cell_types
    cell_types_per_cell_type_matrix = nbhd_by_ct_matrix.groupby('CT').sum()
    if normalise:
        cell_types_per_cell_type_matrix = cell_types_per_cell_type_matrix.div(cell_types_per_cell_type_matrix.sum(axis=1), axis=0)
    return(cell_types_per_cell_type_matrix)


def compute_neighbour_enrichment(adata, spatial_key, cell_type_key = "leiden"):
    """ This function calculates P values for whether cell types are more frequently 
    neighbours than expected by chance. It calculates P values 
    analytically using a hypergeometric test on the edges of the spatial connectivities
    graph.

    Parameters
    ----------
    adata : anndata 
        Anndata object with spatial connectivities in adata.obsp[spatialKey],
        and cell type information in adata.obsp[cellTypeKey]
    spatial_key : str
        Key where spatial connectivities are stored in adata.obsp.
    cell_type_key : str
        Key where cell type information is stored in adata.obs.
        
    Returns
    -------
    pd.DataFrame
        A square pandas dataframe containing upper tail p values describing
    whether two  cell types are more frequently found together than
    expected by chance.
    """
    cell_types = adata.obs[cell_type_key]
    nbhd_by_ct_matrix = compute_nbhd_by_ct_matrix(adata,spatial_key, cell_type_key =  cell_type_key)
    cell_type_matrix_numbers = compute_cell_types_per_cell_type_matrix(nbhd_by_ct_matrix, cell_types, False) 
    ct_edges = cell_type_matrix_numbers.sum(axis=1)
    cell_types_names = cell_type_matrix_numbers.columns
    results = pd.DataFrame(0, index=cell_types_names, columns=cell_types_names)
    results.columns = cell_types_names 
    results.rows = cell_types_names 
    for ct1 in cell_types_names:
        for ct2 in cell_types_names:
            N = ct_edges[ct1]
            k = cell_type_matrix_numbers.loc[ct1,ct2]
            M = sum(ct_edges)
            n = ct_edges[ct2]
            pval = scipy.stats.hypergeom.sf(k, M, n, N)
            results.loc[ct1,ct2] = pval
    return(results)

def cell_types_per_cell_type_graph(cell_types_per_cell_type_matrix,
                                               colors=False,
                                               self_edges=False,
                                               min_weight=0,
                                               edge_weighting=20,
                                               edge_curved=0.2,
                                               arrow_size=4,
                                               arrow_width=4):
    """ This function converts a pandas dataframe as found by
    cellTypesPerCellTypeMatrix into a directed igraph
    whose vertices correspond to seurat_clusters and whose
    edge correspond to occupancy fraction.

    Parameters
    ----------
    cell_types_per_cell_type_matrix :  pd.DataFrame
        A pandas dataframe as found by compute_cell_types_per_cell_type_matrix. 
    colors : bool | pd.DataFrame
        Either False (default) or pandas dataframe where the index is the cell types and
        the column "color" colors to use for those cell types (as returned by getColors())
    self_edges : bool
        Whether to depict self-edges, defaults to False
    min_weight : float
        Allows one to exclude edges of low weight.
        Defaults to 0, thus including all edges.
    edge_weighting : float | int
        A parameter used to thicken the edges
        in the display.  Defaults to 20.
    edge_curved : float | int
        A parameter to set curvature of the edges.
        Defaults to 0.2
    arrow_size : float | int
        A parameter to set arrow size. Defaults to 4.
    arrow_width : float | int
        A parameter to set arrow width. Defaults to 4.
    
    Returns
    -------
    graph, fig
    """
    mat = cell_types_per_cell_type_matrix.copy() 
    mat[mat < min_weight] = 0
    graph = igraph.Graph.Weighted_Adjacency(mat, mode='directed',loops=self_edges)
    graph.coords = graph.layout_fruchterman_reingold()
    graph.es["weight"] = edge_weighting * np.array(graph.es["weight"]) 
    fig, ax = plt.subplots()
    if isinstance(colors, pd.DataFrame):
        graph.vs["color"] = colors.loc[graph.vs["name"],"color"]
        igraph.plot(graph, layout = graph.coords, vertex_label =  graph.vs["name"], vertex_color = graph.vs["color"], edge_width = graph.es["weight"], edge_curved = edge_curved, arrow_size = arrow_size, arrow_width = arrow_width, target = ax)
    else:
        igraph.plot(graph, layout = graph.coords, vertex_label =  graph.vs["name"], edge_curved = edge_curved, arrow_size = arrow_size, arrow_width = arrow_width, target = ax)
    return(graph,fig)
