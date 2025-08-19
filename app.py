# -*- coding: utf-8 -*-
import dash # type: ignore
import dash_bootstrap_components as dbc # type: ignore
from dash import dcc, html, Input, Output, State # type: ignore
import plotly.express as px # type: ignore
import plotly.graph_objects as go # type: ignore
import pandas as pd # type: ignore
import numpy as np # type: ignore

# --- Data Loading and Preparation ---
data_path = 'Telco-Customer-Churn.csv' # Updated path
try:
    df = pd.read_csv(data_path)
    # Basic data cleaning/preparation (similar to original)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    # Fill missing TotalCharges based on tenure * MonthlyCharges (a simple approach)
    # Calculate average monthly charge for imputation if needed
    avg_monthly_charge = df['MonthlyCharges'].mean()
    df['TotalCharges'] = df.apply(
        lambda row: row['tenure'] * row['MonthlyCharges'] if pd.isna(row['TotalCharges']) and row['tenure'] > 0 else row['TotalCharges'],
        axis=1
    )
    # If still missing (e.g., tenure=0), fill with a small value or mean/median
    df['TotalCharges'].fillna(df['MonthlyCharges'], inplace=True) # Fill remaining NaNs, maybe with MonthlyCharges

    df['SeniorCitizen'] = df['SeniorCitizen'].map({1: 'Yes', 0: 'No'})
    print("Synthetic data loaded and prepared successfully.")
except FileNotFoundError:
    print(f"Error: File not found at {data_path}")
    df = pd.DataFrame() # Create empty DataFrame on error
except Exception as e:
    print(f"Error loading or preparing data: {e}")
    df = pd.DataFrame()

# --- Initialize the Dash App ---
# Using FLATLY theme and enabling responsiveness
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY], 
                meta_tags=[{'name': 'viewport', 'content': 'width=device-width, initial-scale=1'}])
app.title = "Telco Churn Analysis Dashboard"

# --- Reusable Plotly Template ---
plotly_template = "plotly_white"

# --- Helper Functions for Plotting (Optional but good practice) ---
def create_empty_figure(message="No data to display"): 
    """Creates an empty Plotly figure with a message."""
    fig = go.Figure()
    fig.add_annotation(text=message, xref="paper", yref="paper",
                       x=0.5, y=0.5, showarrow=False,
                       font=dict(size=16))
    fig.update_layout(xaxis_visible=False, yaxis_visible=False)
    return fig

# --- App Layout --- 
app.layout = dbc.Container([
    # Header
    dbc.Row([
        dbc.Col(html.H1(
            'لوحة تحكم تحليل بيانات العملاء (Telco Churn)',
            className='text-center text-primary my-4'
        ))
    ]),

    # Data Loading Status
    dbc.Row([
        dbc.Col(html.Div(
            id='data-loading-status',
            children=f'تم تحميل البيانات بنجاح ({df.shape[0]} صفوف و {df.shape[1]} أعمدة).' 
            if not df.empty else 'خطأ في تحميل البيانات.',
            className='text-center text-muted mb-4'
        ))
    ]),

    # --- Filters --- 
    dbc.Row([
        dbc.Col([ # Filter Column 1
            dbc.Label('اختر نوع العقد:', html_for='contract-dropdown', className='fw-bold'),
            dcc.Dropdown(
                id='contract-dropdown',
                options=[{'label': 'الكل', 'value': 'All'}] + 
                        [{'label': i, 'value': i} for i in sorted(df['Contract'].unique())] if not df.empty else [],
                value='All',
                clearable=False,
            )
        ], width=12, md=4, className='mb-3'),
        dbc.Col([ # Filter Column 2
            dbc.Label('اختر الجنس:', html_for='gender-dropdown', className='fw-bold'),
            dcc.Dropdown(
                id='gender-dropdown',
                options=[{'label': 'الكل', 'value': 'All'}] + 
                        [{'label': i, 'value': i} for i in sorted(df['gender'].unique())] if not df.empty else [],
                value='All',
                clearable=False,
            )
        ], width=12, md=4, className='mb-3'),
        dbc.Col([ # Filter Column 3
            dbc.Label('هل هو من كبار السن؟', html_for='senior-dropdown', className='fw-bold'),
            dcc.Dropdown(
                id='senior-dropdown',
                options=[{'label': 'الكل', 'value': 'All'}] + 
                        [{'label': i, 'value': i} for i in sorted(df['SeniorCitizen'].unique())] if not df.empty else [],
                value='All',
                clearable=False,
            )
        ], width=12, md=4, className='mb-3'),
    ], className='mb-4 p-3 border rounded bg-light shadow-sm'),

    # --- Tabs for Different Views --- 
    dbc.Tabs([
        dbc.Tab(label="نظرة عامة على التغيير (Churn)", tab_id="tab-churn-overview", children=[
            dbc.Row([
                dbc.Col(dbc.Card(dcc.Graph(id='churn-pie-chart', figure=create_empty_figure())), width=12, lg=6, className='my-3'),
                dbc.Col(dbc.Card(dcc.Graph(id='churn-by-gender-bar', figure=create_empty_figure())), width=12, lg=6, className='my-3'),
            ]),
            dbc.Row([
                dbc.Col(dbc.Card(dcc.Graph(id='churn-by-senior-bar', figure=create_empty_figure())), width=12, lg=6, className='my-3'),
                dbc.Col(dbc.Card(dcc.Graph(id='churn-by-contract-bar', figure=create_empty_figure())), width=12, lg=6, className='my-3'),
            ]),
        ]),
        dbc.Tab(label="تحليل الخصائص الديموغرافية والخدمات", tab_id="tab-demographics-services", children=[
            dbc.Row([
                dbc.Col(dbc.Card(dcc.Graph(id='tenure-hist', figure=create_empty_figure())), width=12, lg=6, className='my-3'),
                dbc.Col(dbc.Card(dcc.Graph(id='monthly-charges-hist', figure=create_empty_figure())), width=12, lg=6, className='my-3'),
            ]),
            dbc.Row([
                dbc.Col(dbc.Card(dcc.Graph(id='internet-service-bar', figure=create_empty_figure())), width=12, lg=6, className='my-3'),
                dbc.Col(dbc.Card(dcc.Graph(id='payment-method-bar', figure=create_empty_figure())), width=12, lg=6, className='my-3'),
            ]),
        ]),
        dbc.Tab(label="العلاقات بين المتغيرات", tab_id="tab-relationships", children=[
             dbc.Row([
                dbc.Col(dbc.Card(dcc.Graph(id='tenure-monthly-scatter', figure=create_empty_figure())), width=12, lg=8, className='my-3'),
                dbc.Col(dbc.Card(dcc.Graph(id='total-charges-hist', figure=create_empty_figure())), width=12, lg=4, className='my-3'), # Added Total Charges Hist
            ]),
             dbc.Row([
                 dbc.Col(dbc.Card(dcc.Graph(id='churn-rate-by-tenure-group', figure=create_empty_figure())), width=12, className='my-3'),
             ])
        ]),
    ], id="tabs", active_tab="tab-churn-overview", className="mt-4"),

], fluid=True) # Use fluid container for full width

# --- Callbacks --- 
@app.callback(
    [
        Output('churn-pie-chart', 'figure'),
        Output('churn-by-gender-bar', 'figure'),
        Output('churn-by-senior-bar', 'figure'),
        Output('churn-by-contract-bar', 'figure'),
        Output('tenure-hist', 'figure'),
        Output('monthly-charges-hist', 'figure'),
        Output('internet-service-bar', 'figure'),
        Output('payment-method-bar', 'figure'),
        Output('tenure-monthly-scatter', 'figure'),
        Output('total-charges-hist', 'figure'),
        Output('churn-rate-by-tenure-group', 'figure'),
    ],
    [
        Input('contract-dropdown', 'value'),
        Input('gender-dropdown', 'value'),
        Input('senior-dropdown', 'value')
    ]
)
def update_charts(selected_contract, selected_gender, selected_senior):
    if df.empty:
        # Return empty figures if data loading failed
        return [create_empty_figure("Data loading failed")] * 11

    # --- Apply Filters ---
    filtered_df = df.copy()
    if selected_contract != 'All':
        filtered_df = filtered_df[filtered_df['Contract'] == selected_contract]
    if selected_gender != 'All':
        filtered_df = filtered_df[filtered_df['gender'] == selected_gender]
    if selected_senior != 'All':
        filtered_df = filtered_df[filtered_df['SeniorCitizen'] == selected_senior]

    if filtered_df.empty:
        # Return empty figures if filters result in no data
        return [create_empty_figure("No data matches the selected filters")] * 11

    # --- Generate Figures --- 
    # Color map for Churn
    churn_color_map = {'No': '#636EFA', 'Yes': '#EF553B'} # Blue for No, Red for Yes

    # 1. Churn Distribution (Pie Chart)
    churn_counts = filtered_df['Churn'].value_counts().reset_index()
    churn_counts.columns = ['Churn', 'Count']
    fig_churn_pie = px.pie(churn_counts, names='Churn', values='Count', 
                           title='توزيع التغيير (Churn) العام',
                           color='Churn', color_discrete_map=churn_color_map,
                           template=plotly_template, hole=0.3)
    fig_churn_pie.update_layout(title_x=0.5, legend_title_text='هل تغير العميل؟')

    # 2. Churn by Gender (Bar Chart)
    churn_gender = filtered_df.groupby('gender')['Churn'].value_counts(normalize=True).mul(100).rename('Percentage').reset_index()
    fig_churn_gender = px.bar(churn_gender, x='gender', y='Percentage', color='Churn',
                              title='نسبة التغيير حسب الجنس',
                              labels={'gender': 'الجنس', 'Percentage': 'النسبة المئوية (%)'},
                              color_discrete_map=churn_color_map, template=plotly_template, barmode='group')
    fig_churn_gender.update_layout(title_x=0.5, yaxis_ticksuffix='%')

    # 3. Churn by Senior Citizen (Bar Chart)
    churn_senior = filtered_df.groupby('SeniorCitizen')['Churn'].value_counts(normalize=True).mul(100).rename('Percentage').reset_index()
    fig_churn_senior = px.bar(churn_senior, x='SeniorCitizen', y='Percentage', color='Churn',
                              title='نسبة التغيير حسب حالة كبار السن',
                              labels={'SeniorCitizen': 'من كبار السن؟', 'Percentage': 'النسبة المئوية (%)'},
                              color_discrete_map=churn_color_map, template=plotly_template, barmode='group')
    fig_churn_senior.update_layout(title_x=0.5, yaxis_ticksuffix='%')

    # 4. Churn by Contract Type (Bar Chart)
    churn_contract = filtered_df.groupby('Contract')['Churn'].value_counts(normalize=True).mul(100).rename('Percentage').reset_index()
    fig_churn_contract = px.bar(churn_contract, x='Contract', y='Percentage', color='Churn',
                                title='نسبة التغيير حسب نوع العقد',
                                labels={'Contract': 'نوع العقد', 'Percentage': 'النسبة المئوية (%)'},
                                color_discrete_map=churn_color_map, template=plotly_template, barmode='group')
    fig_churn_contract.update_layout(title_x=0.5, yaxis_ticksuffix='%')

    # 5. Tenure Distribution (Histogram)
    fig_tenure_hist = px.histogram(filtered_df, x='tenure', nbins=30, 
                                 title='توزيع مدة البقاء (بالأشهر)',
                                 labels={'tenure': 'مدة البقاء (أشهر)'},
                                 template=plotly_template, color_discrete_sequence=px.colors.qualitative.Pastel)
    fig_tenure_hist.update_layout(bargap=0.1, title_x=0.5)

    # 6. Monthly Charges Distribution (Histogram)
    fig_monthly_charges_hist = px.histogram(filtered_df, x='MonthlyCharges', nbins=30, 
                                 title='توزيع الرسوم الشهرية',
                                 labels={'MonthlyCharges': 'الرسوم الشهرية'},
                                 template=plotly_template, color_discrete_sequence=px.colors.qualitative.Pastel1)
    fig_monthly_charges_hist.update_layout(bargap=0.1, title_x=0.5)

    # 7. Internet Service Distribution (Bar Chart)
    internet_counts = filtered_df['InternetService'].value_counts().reset_index()
    internet_counts.columns = ['InternetService', 'Count']
    fig_internet_bar = px.bar(internet_counts, x='InternetService', y='Count',
                              title='توزيع أنواع خدمة الإنترنت',
                              labels={'InternetService': 'نوع خدمة الإنترنت', 'Count': 'عدد العملاء'},
                              template=plotly_template, color_discrete_sequence=px.colors.qualitative.Set2)
    fig_internet_bar.update_layout(title_x=0.5)

    # 8. Payment Method Distribution (Bar Chart)
    payment_counts = filtered_df['PaymentMethod'].value_counts().reset_index()
    payment_counts.columns = ['PaymentMethod', 'Count']
    fig_payment_bar = px.bar(payment_counts, x='PaymentMethod', y='Count',
                             title='توزيع طرق الدفع',
                             labels={'PaymentMethod': 'طريقة الدفع', 'Count': 'عدد العملاء'},
                             template=plotly_template, color_discrete_sequence=px.colors.qualitative.Set3)
    fig_payment_bar.update_layout(title_x=0.5)

    # 9. Tenure vs Monthly Charges (Scatter Plot)
    fig_tenure_monthly_scatter = px.scatter(filtered_df, x='tenure', y='MonthlyCharges', color='Churn',
                                          title='العلاقة بين مدة البقاء والرسوم الشهرية',
                                          labels={'tenure': 'مدة البقاء (أشهر)', 'MonthlyCharges': 'الرسوم الشهرية'},
                                          color_discrete_map=churn_color_map,
                                          template=plotly_template,
                                          hover_data=['customerID', 'Contract'])
    fig_tenure_monthly_scatter.update_layout(title_x=0.5)

    # 10. Total Charges Distribution (Histogram)
    fig_total_charges_hist = px.histogram(filtered_df, x='TotalCharges', nbins=40, 
                                 title='توزيع إجمالي الرسوم',
                                 labels={'TotalCharges': 'إجمالي الرسوم'},
                                 template=plotly_template, color_discrete_sequence=px.colors.qualitative.Bold)
    fig_total_charges_hist.update_layout(bargap=0.1, title_x=0.5)

    # 11. Churn Rate by Tenure Group (Line Chart)
    # Create tenure groups for better visualization
    bins = [0, 12, 24, 36, 48, 60, 72]
    labels = ['0-12', '13-24', '25-36', '37-48', '49-60', '61-72']
    filtered_df['tenure_group'] = pd.cut(filtered_df['tenure'], bins=bins, labels=labels, right=True)
    churn_by_tenure_group = filtered_df.groupby('tenure_group')['Churn'].apply(
        lambda x: (x == 'Yes').sum() / len(x) * 100
    ).reset_index()
    fig_churn_tenure_group = px.line(churn_by_tenure_group, x='tenure_group', y='Churn',
                                     title='معدل التغيير حسب مجموعات مدة البقاء',
                                     labels={'tenure_group': 'مجموعة مدة البقاء (أشهر)', 'Churn': 'معدل التغيير (%)'},
                                     template=plotly_template, markers=True)
    fig_churn_tenure_group.update_layout(title_x=0.5, yaxis_ticksuffix='%')
    fig_churn_tenure_group.update_traces(line_color='#EF553B') # Use churn color

    return (
        fig_churn_pie, fig_churn_gender, fig_churn_senior, fig_churn_contract,
        fig_tenure_hist, fig_monthly_charges_hist, fig_internet_bar, fig_payment_bar,
        fig_tenure_monthly_scatter, fig_total_charges_hist, fig_churn_tenure_group
    )

# --- Run the App --- 
if __name__ == '__main__':
    # Make sure to run on 0.0.0.0 to be accessible externally
    # Port 8050 is the default for Dash
    app.run(debug=False, host='0.0.0.0', port=8050) # Set debug=False for production/sharing

