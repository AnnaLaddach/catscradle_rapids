import pandas as pd
import cupyx
import scipy
from sklearn.preprocessing import StandardScaler
import rapids_singlecell as rsc
from plotnine import *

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

def make_dotplot_cupy(adata, features, category_key = "leiden", raw = True, scale = False):
    """This function makes a dot plot where the dots are sized according
    to the percentage of cells of a category that possess a feature and are
    coloured according to the average expression/presence of that feature 

    Parameters
    ----------
    adata : anndata 
        anndata object and category information in adata.obs[category_key].
    features : list
        List of features to plot.
    category_key : str
        key where category information is stored in adata.obs.
    raw : boolean
        use feature "expression" values in adata.raw.X (default True)
    scale: boolean
        standard scale mean gene expression values across samples
    
    Returns
    -------
    ggplot object
        dot plot
    """
    if raw:     
        mat = adata.raw[:,features].X.copy()
    else:
        mat = adata[:,features].X.copy()
    if isinstance(mat,cupyx.scipy.sparse._csr.csr_matrix) or isinstance(mat,scipy.sparse._csr.csr_matrix):
        mat = mat.toarray()
    print(type(mat))
    means = {}
    percents = {}
    for category in set(adata.obs[category_key]):
        means[category] = mat[adata.obs[category_key] == category,:].mean(axis = 0)
        percent = mat[adata.obs[category_key] == category,:] > 0
        percents[category] = percent.sum(axis = 0)/percent.shape[0]
    means = pd.DataFrame.from_dict(means, orient = "index")
    if scale:
        sc = StandardScaler()
        scaled = sc.fit_transform(means)
        means = pd.DataFrame(scaled, columns=means.columns, index = means.index)
    percents = pd.DataFrame.from_dict(percents, orient = "index")
    means.columns = features
    percents.columns = features
    results = means.melt(ignore_index=False).reset_index()
    results.columns = ["group","feature", "mean"]
    results["percent"] = percents.melt(ignore_index=False).reset_index().iloc[:,-1]
    results["percent"] = results["percent"].astype("float64")
    results["mean"] = results["mean"].astype("float64")
    results["group"] = results["group"].astype("category")
    results["group"] = results["group"].cat.reorder_categories(adata.obs[category_key].cat.categories, ordered=True)
    results["feature"] = results["feature"].astype("category")
    results["feature"] = results["feature"].cat.reorder_categories(features, ordered=True)
    p = (ggplot(results, aes(x="feature", y="group")) + geom_point(aes(size = "percent",fill = "mean"), color = "#D3D3D3")
     + theme_classic() + theme(axis_text_x = element_text(angle = 90, vjust = 1, hjust=0.5)) + scale_fill_gradient(low = "#FFFFFF", high = "#8B0000") 
     + guides(color=guide_legend(title="Mean expression"), size=guide_legend(title = "Percent expressed")) + ylab("Group") + xlab("Feature"))
    return(p)



def perform_de(adata, category_key):
    """This function calls the rapids_singlecell function "rank_genes_groups"
    to identify markers for categories and returns results as a pandas dataframe.

    Parameters
    ----------
    adata : anndata 
        anndata object and category information in adata.obs[category_key].
    category_key : str
        key where category information is stored in adata.obs.
    
    Returns
    -------
    plotnine.ggplot.ggplot
        The dotplot in plotnine.ggplot.ggplot format.
    """
    #calculate total genes
    total_genes = adata.shape[1]

    #calculate marker genes
    rsc.tl.rank_genes_groups(adata, groupby=category_key,method='wilcoxon', key_added='rank_genes',n_genes = total_genes)
    de  = pd.DataFrame({'genes':[],'logfoldchanges':[],'pvals':[],'cluster':[]})
    for group in set(adata.obs[category_key]):
        d = {'genes': adata.uns['rank_genes']['names'][group],\
         'logfoldchanges': adata.uns['rank_genes']['logfoldchanges'][group],\
         'pvals':adata.uns['rank_genes']['pvals'][group],\
         'pvals_adj':adata.uns['rank_genes']['pvals_adj'][group],\
         'cluster':group}
        de = pd.concat([de,pd.DataFrame(d)])
    return(de)

def get_top_de_genes(adata, de, category_key, n_genes = 10, lfc_cutoff = 1, pvals_adj_cutoff = 0.05):
    """This takes an anndata object, a dataframe of differentially expressed genes (as returned
    by perform_de) and a category key, and returns the top (n_genes) differentially expressed genes
    per category.

    Parameters
    ----------
    adata : anndata 
        Anndata object and category information in adata.obs[category_key].
    category_key : str
        Key where category information is stored in adata.obs.
    n_genes : int
        Number of differentially expressed genes to return per category. Defaults to 10.
    lfc_cutoff : int | float
        Only genes with a LFC higher than this cutoff are returned. Defaults to 1.
    pvals_adj_cutoff : 
        Only genes with adjusted pvalues lower than this cutoff are returned. Defaults to 0.05.
    
    Returns
    -------
    list
        The top n_genes differentially expressed genes per category.
    """
    genes = []
    for cluster in adata.obs[category_key].cat.categories:
        cluster_genes = de["genes"][(de["logfoldchanges"] > lfc_cutoff) & (de["pvals_adj"] < pvals_adj_cutoff) & (de["cluster"] == cluster)].values 
        n_genes_select = min(len(cluster_genes), n_genes)
        genes.extend(cluster_genes[:n_genes_select])
    genes = list(dict.fromkeys(genes)) 
    return genes



def plot_cell_types(adata, sample_name, 
                    sample_key = "sample", cell_type_key = "leiden", 
                    color = "red", na_color = "#D3D3D340", size = 0.5, stroke = 0):
    """This function makes a multipanelled plot where each panel shows the same sample but with 
    individual cell types highlighted in a chosen color. Cell centroids are represented as dots.

    Parameters
    ----------
    adata : anndata 
        anndata object with spatial connectivities in adata.obsp[spatial_key],
        and cell type information in adata.obsp[cell_type_key]
    sample_name : str 
        Name of sample to plot.
    sample_key : str
        Key where sample information is stored in adata.obs. Defaults to "sample".
    cell_type_key : str
        Key where cell type information is stored in adata.obs. Defaults to "leiden".
    color : str | hex code
        Name of color to plot highlighted cell types.
    na_color : str | hex code
        Color to plot non-highlighted cells.
    size : float | int
        Dot size to plot cell centroids.
        
    
    
    Returns
    -------
    ggplot object 
    """
    plot_data = []
    sample_data = adata.obs.loc[adata.obs[sample_key] == sample_name, ["centroid_x","centroid_y",cell_type_key]]
    for cell_type in adata.obs[cell_type_key].cat.categories:
        cell_type_data = sample_data.copy()
        cell_type_data["COI"] = pd.NA
        cell_type_data["COI"][cell_type_data[cell_type_key] == cell_type] = "COI"
        cell_type_data["cell_type"] = cell_type
        plot_data.append(cell_type_data)
    plot_data = pd.concat(plot_data)
    plot_data["cell_type"] = pd.Categorical(plot_data["cell_type"], categories = adata.obs[cell_type_key].cat.categories, ordered = True)
    p = (ggplot(plot_data, aes(x="centroid_x", y="centroid_y")) 
    + geom_point(aes(color = "COI"), size = size, stroke = stroke) 
    + theme_classic() + scale_color_manual(values = [color], na_value = na_color) 
    + coord_fixed() 
    + facet_wrap("cell_type")) 
    return(p)
