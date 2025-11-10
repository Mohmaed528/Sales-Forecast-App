import streamlit as st
import pandas as pd
from prophet import Prophet
from prophet.plot import plot_plotly

st.set_page_config(
    page_title="Forecasting Dataset",
    layout="wide",
)

st.header('Upload Your Data File')



upload_data = st.file_uploader('Upload your data (csv | xlsx)',type=['csv','xlsx'])
if upload_data is not None:
    st.success('File Uploaded successfully')

    try:
        df = pd.read_csv(upload_data,encoding='latin1')


    except Exception as e:
        df = pd.read_excel(upload_data)



    st.dataframe(df.head())

    st.header('Step 2: Configure'
              ' Your Forecast')

    columns = df.columns.tolist()

    date = st.selectbox('Select The Date column(Order Date)',columns)
    value = st.selectbox('Select The Value column(Sales)',columns)



    period_forcasting_you_need = st.slider(

        'Select Number of Days you need to forcast',

        min_value=30,
        max_value=1000,
        value=365,
    )

    if st.button('Forecast'):
        st.info('Processing...')

        df[date] = pd.to_datetime(df[date])

        df_selected = df[[date,value]]

        df_group = df_selected.groupby(pd.Grouper(key=date,freq='D'))[value].sum().reset_index()


        df_prophet = df_group.rename(columns={date:'ds',
                                              value:'y'})


        m = Prophet(daily_seasonality=True,weekly_seasonality=True,yearly_seasonality=True)
        m.fit(df_prophet)




        features = m.make_future_dataframe(periods=period_forcasting_you_need)
        forecast = m.predict(features)


        st.header('Graph Of Forcasting')

        st.subheader('1 - Forecast Plot')
        fig1 = plot_plotly(m, forecast)
        st.plotly_chart(fig1, use_container_width=True)


        st.subheader('2 - Forecast Components')
        fig2 = m.plot_components(forecast)
        st.pyplot(fig2)





        forecast_rename = forecast.rename(columns={'ds':'Date',
                                                   'yhat':f'Forecast {value}',
                                                   'yhat_lower':'Forecast Lower',
                                                   'yhat_upper':'Forecast Upper',
                                                                                })


        st.subheader('3 - Forecast Data (Last 15 days)')
        st.dataframe(forecast_rename[['Date', f'Forecast {value}', 'Forecast Lower', 'Forecast Upper']].tail(15))


        st.caption("Developed by Mohamed 🤍")



















