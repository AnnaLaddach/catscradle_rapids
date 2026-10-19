import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import cupy
import igraph
import cupyx
import scipy
import seaborn as sns
from collections import Counter
from ._utils import *
from plotnine import *

def get_ligand_receptor_pairs_in_panel(adata, lrn):
    """This functions takes an anndata object and a ligand 
    receptor network and subsets the ligand receptor network
    to those pairs that occur in the panel

    Parameters
    ----------
    adata : anndata 
        Anndata object.
    lrn : pd.DataFrame 
        Pandas dataframe with columns "ligand" and "receptor".
    
    Returns
    -------
    	 pd.DataFrame
    The filtered ligand-receptor network.
    """
    lrn = lrn.copy()
    lrn = lrn.loc[lrn.ligand.isin(adata.var_names) & lrn.receptor.isin(adata.var_names),:]
    lrn.ligand = lrn.ligand.replace("_","-")
    lrn.receptor = lrn.receptor.replace("_","-")
    lrn = lrn.drop_duplicates()
    return(lrn)


def perform_ligand_receptor_analysis(adata, lrn,
                                cell_type_key = "leiden",
                                spatial_key = "spatial_connectivities",
                                conditional = False,
                                min_edges_pos = 10):
    """Given an anndata object, and a ligand-receptor 
    network this function identifies ligand-receptor 
    interactions between neighbouring cells, identifies
    ligand-receptor interactions within and between clusters
    and calculates whether these are observed more frequently 
    than expected by chance using an analytical approach.
    
    Parameters
    ----------
    adata : anndata 
        Anndata object.
    lrn : pd.DataFrame 
        Pandas dataframe with columns "ligand" and "receptor".
    cell_type_key : str
        key where cell type information is stored in adata.obs.
    spatial_key : str
        key where spatial connectivities are stored in adata.obsp.
    conditional : bool
        If True p-values will be calculated given the proportion of cells that express 
    ligands and receptors in the specific clusters. Otherwise global proportions 
    of ligand and receptor expression are used. Defaults to False.
    min_edges_pos : int
        the minimum edges that need to be positive for a ligand-receptor interaction 	
        between two clusters for a p-value to be calculated. 	
        
    Returns
    -------
         dictionary
    A dictionary with keys:
        interactions_on_edges - a sparse matrix where the rownames give pairs of 
        neighbouring cells and column names give ligand-receptor pairs. 
        Entries are True if the ligand is expressed in the first cell and the 
        receptor is expressed in the second cell and False if not.
    interactions_on_edges_meta - a pandas dataframe where the first two columns are the
        cells that comprise the edges in interactions_on_edges, and the next two
        columns are their clusters.
    total_interactions_by_cluster - a pandas dataframe where the rownames are 
        sender-receiver cluster pairs and column names are ligand receptor pairs. 
        Entries are total numbers of edges on which particular ligand receptor 
        interactions are present.
    mean_interactions_by_cluster - a dataframe where the rownames are 
        sender-receiver cluster pairs and column names are ligand receptor pairs. 
        Entries are total numbers of edges on which particular ligand receptor 
        interactions are present (for that cluster pair) divided by the total number 
        of edges between those clusters.
    pvalues - a pandas dataframe where the rownames are sender-receiver cluster pairs 
        and column names are ligand receptor pairs. Entries are uppertail p-values 
        describing whether a particular ligand receptor interaction is observed more 
        frequently between 2 clusters than expected.
    total_edges - a pandas dataframe with the total edges between cluster pairs.
    """
    cell_types = adata.obs[cell_type_key].copy().replace("_","-")
    
    lrn = get_ligand_receptor_pairs_in_panel(adata,lrn)
    spatial_key = spatial_key
    spatial_graph = scipy.sparse.csr_matrix.tocoo(adata.obsp[spatial_key])
    
    #get binarised matrix
    mat = get_binarised_matrix(adata)
    lig_rec = set(list(lrn.ligand) + list(lrn.receptor))
    
    #subset to ligands and receptors
    selected = adata.var_names.isin(lig_rec)
    gene_names = adata.var_names[selected]
    mat = mat[:,selected]
    
    #get indices for ligands and receptors in binarased matrix
    lig_idx = [list(gene_names).index(gene) for gene in lrn.ligand]
    rec_idx = [list(gene_names).index(gene) for gene in lrn.receptor]
    
    #Get binarised matrix where each column is the ligand from the LRN (genes are repeated
    #if the same ligand appears multiple times in the LRN, and each row is a cell (nodeA) in the spatial graph 
    #(again a cell can appear multiple times in the spatial graph.
    mat_lig = mat[:,lig_idx]
    mat_lig = mat_lig[spatial_graph.coords[0],:]
    
    #Get binarised matrix where each column is the receptor from the LRN (genes are repeated                              
    #if the same receptor appears multiple times in the LRN, and each row is a cell (nodeB in the spatial graph 
    #(again a cell can appear multiple times in the spatial graph.
    mat_rec = mat[:,rec_idx]
    mat_rec = mat_rec[spatial_graph.coords[1],:]
    
    #Calculate which edges are positive for an interaction using
    #element-wise multiplication
    interactions_on_edges = mat_lig.multiply(mat_rec)
    
    #convert to coordinate format - sc-rapids specific
    interactions_on_edges_coo = cupyx.scipy.sparse.coo_matrix(interactions_on_edges)
    
    #summarise cluster pairs for the spatial graph and ligand receptor pairs in the LRN
    interactions_on_edges_meta_data  = pd.DataFrame({"sender_cell":list(adata.obs_names[spatial_graph.coords[0]]),"receiver_cell":list(adata.obs_names[spatial_graph.coords[1]]),"sender_cluster":list(
    cell_types.iloc[spatial_graph.coords[0]]), "receiver_cluster":list(
    cell_types.iloc[spatial_graph.coords[1]].values)})
    cluster_pair_names = interactions_on_edges_meta_data.sender_cluster + "_" + interactions_on_edges_meta_data.receiver_cluster 
    lig_rec_names = lrn.ligand + "_" + lrn.receptor
    lig_rec_names.index = range(len(lig_rec_names))
    
    #annotate interactions_on_edges with cluster pairs and ligand receptor pairs - sc-rapids specific
    interactions_on_edges_anno = pd.DataFrame({"cluster_pair":list(cluster_pair_names[cupy.asnumpy(interactions_on_edges_coo.row)]),"lig_rec_pair":list(lig_rec_names[cupy.asnumpy(interactions_on_edges_coo.col)])})
    
    #get total edges positive for each ligand receptor by cluster pair
    total_interactions_by_cluster = pd.crosstab(interactions_on_edges_anno.cluster_pair,interactions_on_edges_anno.lig_rec_pair)
    
    #get the total edges in the spatial graph between clusters
    total_edges = Counter(cluster_pair_names)
    total_edges = pd.DataFrame(total_edges.values(), index = total_edges.keys(), columns = ["cluster_pair"])
    
    #normalise the number positive edges between clusters for a ligand receptor interaction by the number of edges between that cluster pair.
    mean_interactions_by_cluster = total_interactions_by_cluster.div(total_edges.loc[total_interactions_by_cluster.index,"cluster_pair"], axis = "rows")
    
    #get total positive cells per gene
    gene_totals = mat.sum(axis=0)
    
    #get total cells per cluster
    cluster_totals = Counter(cell_types)
    cluster_totals = pd.DataFrame(cluster_totals.values(), index = cluster_totals.keys(), columns = ["n_cells"])
    
    #get total cells
    total_cells = len(cell_types)
    
    #get ncells positive for a gene per cluster - sc-rapids specific
    mat_coo = cupyx.scipy.sparse.coo_matrix(mat)
    
    mat_anno = pd.DataFrame({"cluster":list(
cell_types.iloc[cupy.asnumpy(mat_coo.row)]),"gene":list(gene_names[cupy.asnumpy(mat_coo.col)])})
    cluster_matrix = pd.crosstab(mat_anno.cluster,mat_anno.gene)
    
    #calculate stats
    pvalues = pd.DataFrame(np.nan, index=total_interactions_by_cluster.index, columns=total_interactions_by_cluster.columns)
    
    for ct_pair in total_interactions_by_cluster.index:
        cts = ct_pair.split("_")
        for gene_pair in total_interactions_by_cluster.columns:
            n_edges_pos = total_interactions_by_cluster.loc[ct_pair,gene_pair] 
            if n_edges_pos < min_edges_pos:
                continue
            genes = gene_pair.split("_")
            if conditional:
                p_g1 = cluster_matrix.loc[cts[0],genes[0]]/cluster_totals.loc[cts[0],"nCells"]
                p_g2 = cluster_matrix.loc[cts[1],genes[1]]/cluster_totals.loc[cts[1],"nCells"]
            else:
                p_g1 = gene_totals[0,gene_names == genes[0]]/total_cells
                p_g2 = gene_totals[0,gene_names == genes[1]]/total_cells
            if isinstance(p_g1,cupy.ndarray):
                p_g1 = p_g1.get()
                p_g2 = p_g2.get()
            pvalues.loc[ct_pair,gene_pair] = scipy.stats.binomtest(k=n_edges_pos, n=total_edges.loc[ct_pair,"cluster_pair"], p=p_g1*p_g2, alternative='greater').pvalue
            
    return({"interactions_on_edges":interactions_on_edges,
              "interactions_on_edges_meta":interactions_on_edges_meta_data,
              "total_interactions_by_cluster":total_interactions_by_cluster,
              "mean_interactions_by_cluster": mean_interactions_by_cluster,
              "pvalues":pvalues,
              "total_edges":total_edges})

def make_lr_interaction_heatmap(ligand_receptor_results,
                                  colors = False,
                                  pval_cutoff_cluster_pair = 0.05, 
                                  pval_cutoff_ligrec_pair = 0.05,
                                  sender_clusters = [],
                                  receiver_clusters = []):
    """This function takes ligandReceptorResults and plots a heatmap 
    of -log10(pvalues + 0.001).

    Parameters
    ----------
    ligand_receptor_results : dictionary 
        As returned by perform_ligand_receptor_analysis().
    colors : bool | pd.DataFrame
        Either False (default) or pandas dataframe where the index is the cell types and
        the column "color" colors to use for those cell types (as returned by get_colors())
    pval_cutoff_cluster_pair : float
    	A cutoff for showing interactions between two
	clusters. A cluster pair must have at least one ligand-receptor interaction
	pvalue <  pval_cutoff_cluster_pair. Defaults to 0.05.
    pval_cutoff_ligrec_pair : float
    	A cutoff for showing interactions between a 
	ligand and receptor. At least one cluster pair must have 
	pvalue <  pval_cutoff_ligrec_pair for ligand-receptor pair. Defaults to 0.05.
    sender_clusters : list
    	A list of sender clusters to display. If the list is empty all clusters will be shown. 
    	Defaults to [].  
    receiver_clusters : list
    	A list of receiver clusters to display. If the list is empty all clusters will be shown. 
    	Defaults to [].  
    
    Returns
    -------
    A seaborn clustergrid instance.
    """
    pvalues = ligand_receptor_results["pvalues"].copy()
    clusters = pd.DataFrame({"clusters":pvalues.index.values})
    clusters[["sender","receiver"]] =clusters.clusters.str.split("_",n = 1, expand = True)
    if len(sender_clusters) > 0:
        pvalues = pvalues.loc[clusters.sender.isin(sender_clusters).values,:]
        clusters = clusters.loc[clusters.sender.isin(sender_clusters).values,:]
    if len(receiver_clusters) > 0:
        pvalues = pvalues.loc[clusters.receiver.isin(receiver_clusters).values,:]
    pvalues_mod = pvalues.copy()
    pvalues_mod[pvalues.isnull()] = 1
    
    selected_pvalues = pvalues.loc[np.min(pvalues_mod, axis = 1) < pval_cutoff_cluster_pair,
                                np.min(pvalues_mod, axis = 0) < pval_cutoff_ligrec_pair]
    selected_pvalues_mod = pvalues_mod.loc[np.min(pvalues_mod, axis = 1) < pval_cutoff_cluster_pair,
                                np.min(pvalues_mod, axis = 0) < pval_cutoff_ligrec_pair]
    
    neglog10_pvalues = -np.log10(selected_pvalues + 0.001)
    neglog10_pvalues_mod = -np.log10(selected_pvalues_mod + 0.001)
    clusters = pd.DataFrame({"clusters":neglog10_pvalues_mod.index.values})
    clusters[["sender","receiver"]] =clusters.clusters.str.split("_",n = 1, expand = True)

    #set colors
    cmap = mpl.colormaps.get_cmap('coolwarm')
    cmap.set_bad("grey") 
    
    if isinstance(colors, pd.DataFrame):
        p = sns.clustermap(neglog10_pvalues_mod,cmap = cmap,  mask=neglog10_pvalues.isnull(),\
                           row_colors = [colors.loc[clusters.sender,"color"].values,colors.loc[clusters.receiver,"color"].values],
                          yticklabels=True, xticklabels = True)
    else:
        p = sns.clustermap(neglog10_pvalues_mod,cmap = cmap,  mask=neglog10_pvalues.isnull(), yticklabels=True, xticklabels = True)   
    return(p)


def make_summed_lr_interaction_heatmap(ligand_receptor_results, plot_type, colors = False, log_scale = True):
    """This function takes ligand_receptor_results and plots a heatmap of the total 
    number of ligand receptor interactions between clusters.

    Parameters
    ----------
    ligand_receptor_results : dictionary 
        As returned by perform_ligand_receptor_analysis().
    plot_type : str 
        One of "total" or "mean" to plot raw total interactions or mean interactions per edge.
    colors : bool | pd.DataFrame
        Either False (default) or pandas dataframe where the index is the cell types and
        the column "color" colors to use for those cell types (as returned by get_colors()).
    log_scale : bool
    	 Plot heatmap using log scale (defaults to True).
    
    Returns
    -------
    A seaborn clustergrid instance.
    """
    if plot_type == "total":
        interactions_by_cluster = ligand_receptor_results["total_interactions_by_cluster"]
    if plot_type == "mean":
        interactions_by_cluster = ligand_receptor_results["mean_interactions_by_cluster"]
    summed_interactions_by_cluster = np.sum(interactions_by_cluster, axis = 1)
    summed_interactions_by_cluster = pd.DataFrame(summed_interactions_by_cluster)
    summed_interactions_by_cluster["cluster_pair"] = summed_interactions_by_cluster.index.values
    summed_interactions_by_cluster[["sender","receiver"]] =summed_interactions_by_cluster.cluster_pair.str.split("_",n = 1, expand = True)
    summed_interactions_by_cluster.columns
    summed_interactions_by_cluster = summed_interactions_by_cluster.pivot(index='sender', columns='receiver', values=0)
    summed_interactions_by_cluster[summed_interactions_by_cluster.isnull()] = 0
    if log_scale:
        summed_interactions_by_cluster = np.log1p(summed_interactions_by_cluster)

    #set colors
    cmap = mpl.colormaps.get_cmap('coolwarm')
    cmap.set_bad("grey") 

    if isinstance(colors, pd.DataFrame):
        p = sns.clustermap(summed_interactions_by_cluster,cmap = cmap, \
                           row_colors = colors.loc[summed_interactions_by_cluster.index,"color"].values,\
                           col_colors = colors.loc[summed_interactions_by_cluster.columns,"color"].values, yticklabels=True, xticklabels = True)
    else:
        p = sns.clustermap(summed_interactions_by_cluster,cmap = cmap,yticklabels=True, xticklabels = True)
    return(p)

def format_data(data, name): 
    """This is a utility function for converting entries in ligand_receptor_results 
    to long format.
    
    Parameters
    ----------
    data : pd.DataFrame
        A data frame with cluster level results (a value from ligand_receptor_results).
    name : str 
        Name to give column of returned data
  
    Returns
    -------
    pd.DataFrame with value from ligand_receptor_results in long format.
    """
    data = data.copy()
    data = data.melt(ignore_index=False).reset_index()
    data.columns = ["cluster_pair","lig_rec_pair", name]
    return(data)

def convert_to_long(ligand_receptor_results):
    """This is a utility function for converting ligand_receptor_results cluster-level 
    results to long format and calculates adjusted FDR values.
    
    Parameters
    ----------
    ligand_receptor_results : dictionary 
        As returned by perform_ligand_receptor_analysis().

    Returns
    -------
    pd.DataFrame with cluster-level ligand_receptor_results in long format.
    """
    results_long = format_data(ligand_receptor_results["total_interactions_by_cluster"], "total")
    results_long["mean"] = format_data(ligand_receptor_results["mean_interactions_by_cluster"], "mean")["mean"]
    results_long["pvalue"] = format_data(ligand_receptor_results["pvalues"], "pvalue")["pvalue"]
    results_long[["sender","receiver"]] =results_long.cluster_pair.str.split("_",n = 1, expand = True)
    pvals = results_long["pvalue"][~results_long["pvalue"].isnull()]
    results_long["fdr"] = np.nan
    results_long.loc[~results_long["pvalue"].isnull(),'fdr'] = scipy.stats.false_discovery_control(pvals.values)
    results_long["neglog10_pvalue"] = -np.log10(results_long["pvalue"] + 0.001)
    return(results_long)

def plot_lr_dotplot(ligand_receptor_results, sender_clusters = [],
                         receiver_clusters = [],  fdr_cutoff = 0.05,pval_cutoff = False, split_by = "sender"):
    """This function takes ligand_receptor_results and plots a heatmap 
    of -log10(pvalues + 0.001).

    Parameters
    ----------
    ligand_receptor_results : dictionary 
        As returned by perform_ligand_receptor_analysis().
    sender_clusters : list
    	A list of sender clusters to display. If the list is empty all clusters will be shown. 
    	Defaults to [].  
    receiver_clusters : list
    	A list of receiver clusters to display. If the list is empty all clusters will be shown. 
    	Defaults to []. 
    fdr_cutoff : float
        Only plot results with FDR < fdr_cutoff (defaults to 0.05).
    pval_cutoff : bool | float
    	Only plot results with p-value < pval_cutoff (defaults to False in which case fdr_cutoff
    	is used).
    split_by : str
    	split plots by "sender" or "receiver" cell types (defaults 
    to "sender").
    
    Returns
    -------
    Matplotlib figure.
    """
    
    if len(sender_clusters) == 0:
        sender_clusters =  set(ligand_receptor_results["interactions_on_edges_meta"]["sender_cluster"])
    if len(receiver_clusters) == 0:
        receiver_clusters =  set(ligand_receptor_results["interactions_on_edges_meta"]["receiver_cluster"])
    ligand_receptor_results_long = convert_to_long(ligand_receptor_results)
    results_long_selected = ligand_receptor_results_long.loc[(ligand_receptor_results_long.sender.isin(sender_clusters))
                                                & (ligand_receptor_results_long.receiver.isin(receiver_clusters)),:]
    results_long_selected = results_long_selected.loc[~results_long_selected["pvalue"].isnull(),:]
    if pval_cutoff:
        results_long_selected = results_long_selected.loc[results_long_selected["pvalue"] < pval_cutoff,:]
    else:
        results_long_selected = results_long_selected.loc[results_long_selected["fdr"] < fdr_cutoff,:]
    if split_by == "receiver":
        p = (ggplot(results_long_selected, aes(x="sender", y="lig_rec_pair")) + geom_point(aes(size = "mean",color = "neglog10_pvalue")) +  facet_wrap("receiver") 
            + theme_classic() + theme(axis_text_x = element_text(angle = 90, vjust = 0.5, hjust=1)) + scale_colour_gradient(low = "#ffcccb", high = "#8B0000") 
            + guides(color=guide_legend(title="-Log10(p-val + 0.001)"), size=guide_legend(title="Mean")) + ylab("") + xlab("Sender") + ggtitle("Receiver"))
    if split_by == "sender":
        p = (ggplot(results_long_selected, aes(x="receiver", y="lig_rec_pair")) + geom_point(aes(size = "mean",color = "neglog10_pvalue")) +  facet_wrap("sender") 
            + theme_classic() + theme(axis_text_x = element_text(angle = 90, vjust = 0.5, hjust=1)) + scale_colour_gradient(low = "#ffcccb", high = "#8B0000") 
            + guides(color=guide_legend(title="-Log10(p-val + 0.001)"), size=guide_legend(title="Mean")) + ylab("") + xlab("Receiver") + ggtitle("sender"))
    print(p) 
    return(p)
