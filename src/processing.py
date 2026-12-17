import numpy as np 
import pandas as pd 

class DataProcessor:

    def __init__(self, data_path: str, currency_path: str):

        self.data_path = data_path
        self.currency_path = currency_path
        self.df = None
        self.df_tenge = None

    def load_data(self):

        self.df = pd.read_csv(self.data_path)
        return self.df

    def load_currency_data(self):

        self.df_tenge = pd.read_csv(self.currency_path)
        return self.df_tenge 

    def _convert_currency(self, df: pd.DataFrame):

        self.df_tenge['data'] = pd.to_datetime(self.df_tenge['data'], format = '%Y-%m-%d')
        df['order_dt'] = pd.to_datetime(df['order_dt']).dt.normalize()
        df['order_ts'] = pd.to_datetime(df['order_ts'])

        df = df.merge(self.df_tenge, left_on='order_dt', right_on='data', how='left')

        df['revenue_rub'] = np.where(
            df['currency_code'] == 'rub',
            df['revenue'], 
            df['revenue'] * df['curs']/df['nominal'],
        )

        df['revenue_rub'] = df['revenue_rub'].round(2)
        return df

    def _cast_types(self, df: pd.DataFrame):

        int_cols = ['revenue', 'tickets_count', 'days_since_prev', 'nominal', 'revenue_rub']
        for col in int_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], downcast='integer')

        float_cols = ['days_since_prev', 'curs']
        for col in float_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], downcast='float')

        return df 

    def _normalize_text(self, df: pd.DataFrame):

        text_cols = ['service_name', 'region_name', 'city_name']
        for col in text_cols:
            if col in df.columns:
                df[col] = (
                    df[col]
                    .astype(str)
                    .str.lower()
                    .str.replace(r'["\'«»“”]', '', regex=True)
                    .str.replace('ё', 'е', regex = False)
                    .str.strip()
                )

        return df

    def _filter_outliers(self, df: pd.DataFrame):

        outliers_threshold = df['revenue_rub'].quantile(0.99)
        return df.loc[df['revenue_rub'] < outliers_threshold].copy()

    def process (self):

        if self.df is None:
            self.load_data()
        if self.df_tenge is None:
            self.load_currency_data()

        df_processed = self.df.copy()
        df_processed = self._convert_currency(df_processed)
        df_processed = self._cast_types(df_processed)
        df_processed = self._normalize_text(df_processed)
        df_processed = self._filter_outliers(df_processed)

        df_processed = df_processed.sort_values(by=['user_id', 'order_ts']).reset_index(drop=True)
        return df_processed 

if __name__ == '__main__':

    processor = DataProcessor(
        data_path='data/afisha_orders.csv',
        currency_path='data/final_tickets_tenge_df.csv'
    )

    clean_df = processor.process() 
    print(clean_df.info())
