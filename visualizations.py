import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from statsmodels.tsa.seasonal import seasonal_decompose

def plot_histogram(df, col):
    fig = px.histogram(df, x=col)
    st.plotly_chart(fig)

def plot_box(df, col):
    fig = px.box(df, y=col)
    st.plotly_chart(fig)

def plot_density(df, col):
    fig = px.density_contour(df, x=col)
    st.plotly_chart(fig)

def plot_bar(df, col):
    fig = px.bar(df[col].value_counts().reset_index(name="count"), x=col, y="count")
    st.plotly_chart(fig)

def plot_pie(df, col):
    fig = px.pie(df, names=col)
    st.plotly_chart(fig)

def plot_violin(df, col1, col2):
    fig = px.violin(df, x=col1, y=col2)
    st.plotly_chart(fig)

def plot_scatter(df, col1, col2):
    fig = px.scatter(df, x=col1, y=col2)
    st.plotly_chart(fig)

def plot_line(df, col1, col2):
    fig = px.line(df, x=col1, y=col2)
    st.plotly_chart(fig)

def plot_heatmap(df):
    corr = df.select_dtypes(include='number').corr()
    fig = px.imshow(corr, text_auto=True)
    st.plotly_chart(fig)

def plot_pairplot(df):
    pairplot_fig = sns.pairplot(df.select_dtypes(include='number')).fig
    st.pyplot(pairplot_fig)

def plot_3d_scatter(df, x, y, z):
    fig = px.scatter_3d(df, x=x, y=y, z=z)
    st.plotly_chart(fig)

def plot_bubble(df, x, y, size):
    fig = px.scatter(df, x=x, y=y, size=size)
    st.plotly_chart(fig)

def plot_time_series(df, time_col, value_col):
    fig = px.line(df, x=time_col, y=value_col)
    st.plotly_chart(fig)

def plot_seasonal_decompose(series, period=12):
    result = seasonal_decompose(series, model='additive', period=period)
    fig, ax = plt.subplots(4, 1, figsize=(10, 8))
    result.observed.plot(ax=ax[0], title='Observed')
    result.trend.plot(ax=ax[1], title='Trend')
    result.seasonal.plot(ax=ax[2], title='Seasonal')
    result.resid.plot(ax=ax[3], title='Residual')
    st.pyplot(fig)

def plot_pca(df, components, color_col=None):
    pca = PCA(n_components=max(components)+1)
    X_pca = pca.fit_transform(df.select_dtypes(include='number'))
    pca_df = pd.DataFrame(X_pca, columns=[f"PC{i}" for i in range(X_pca.shape[1])])
    if color_col:
        pca_df[color_col] = df[color_col]
    fig = px.scatter(pca_df, x=f"PC{components[0]}", y=f"PC{components[1]}", color=color_col)
    st.plotly_chart(fig)

def plot_tsne(df, col1, col2):
    X = df[[col1, col2]].dropna()
    tsne = TSNE(n_components=2, random_state=42)
    X_embedded = tsne.fit_transform(X)
    tsne_df = pd.DataFrame(X_embedded, columns=["TSNE1", "TSNE2"])
    fig = px.scatter(tsne_df, x="TSNE1", y="TSNE2")
    st.plotly_chart(fig)

def plot_umap(X, y=None):
    reducer = umap.UMAP()
    embedding = reducer.fit_transform(X)
    umap_df = pd.DataFrame(embedding, columns=["UMAP1", "UMAP2"])
    if y is not None:
        umap_df['label'] = y
        fig = px.scatter(umap_df, x="UMAP1", y="UMAP2", color='label')
    else:
        fig = px.scatter(umap_df, x="UMAP1", y="UMAP2")
    st.plotly_chart(fig)

def plot_correlation_circle(pca, components, features):
    fig, ax = plt.subplots()
    for i, feature in enumerate(features):
        ax.arrow(0, 0, pca.components_[components[0], i], pca.components_[components[1], i],
                 head_width=0.02, head_length=0.02)
        ax.text(pca.components_[components[0], i], pca.components_[components[1], i], feature)
    ax.set_xlabel(f"PC{components[0]}")
    ax.set_ylabel(f"PC{components[1]}")
    ax.set_title("Correlation Circle")
    ax.grid()
    st.pyplot(fig)

def plot_geo_scatter(df, lat_col, lon_col, color_col=None):
    fig = px.scatter_geo(df, lat=lat_col, lon=lon_col, color=color_col)
    st.plotly_chart(fig)

# plot_pie(df)