import numpy as np 
import pandas as pd 
from phik import phik_matrix

class DataProcessor:

    def __init__(self, data_path: str, currency_path: str):

        self.data_path = data_path
        self.currency_path = currency_path
        self.df = None
        self.df_tenge = None
        self.clean_df = None
        self.user_profile = None
        self.segments = None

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

        int_cols = ['tickets_count', 'nominal']
        for col in int_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], downcast='integer')

        float_cols = ['revenue', 'revenue_rub', 'days_since_prev', 'curs']
        for col in float_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], downcast='float')

        return df 

    def _normalize_text(self, df: pd.DataFrame):

        text_cols = ['service_name', 'region_name', 'city_name', 'event_type_main', 'device_type_canonical']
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
        self.clean_df = df_processed
        return df_processed 


# Задача 3.2

    def build_user_profiles(self, filter_outliers: bool = True):

        if self.clean_df is None:
            self.process()

        profile = self.clean_df.groupby('user_id', as_index=False).agg(
            first_order_dt = ('order_dt', 'first'), 
            last_order_dt = ('order_dt', 'last'), 
            first_device = ('device_type_canonical', 'first'),
            first_region = ('region_name', 'first'),
            first_event_type = ('event_type_main', 'first'),
            orders_count = ('order_id', 'count'),
            avg_revenue = ('revenue_rub', 'mean'), 
            avg_tickets = ('tickets_count', 'mean'),
            avg_time_between_orders = ('days_since_prev', 'mean'),
    )
        days_diff = (profile['last_order_dt'] - profile['first_order_dt']).dt.days
        profile['avg_time_between_orders'] = np.where(
            profile['orders_count'] > 1,
            days_diff / (profile['orders_count'] - 1),
            np.nan   
        )

        profile['is_two'] = (profile['orders_count'] >= 2).astype(int)

        if filter_outliers:

            orders_threshold = profile['orders_count'].quantile(0.99)
            profile = profile.loc[profile['orders_count'] < orders_threshold].copy()

        days_map = {
            0: 'Понедельник', 
            1: 'Вторник', 
            2: 'Среда', 
            3: 'Четверг', 
            4: 'Пятница', 
            5: 'Суббота',
            6: 'Воскресенье'
            }

        profile['first_day_num'] = profile['first_order_dt'].dt.dayofweek
        profile['first_day_name'] = profile['first_day_num'].map(days_map)

        self.user_profile = profile.reset_index(drop=True)
        return self.user_profile

    def calculate_retention_by_segments(self):

        if self.user_profile is None:
            self.build_user_profiles()

        total_users = len(self.user_profile)
        avg_retention = round(self.user_profile['is_two'].mean() * 100, 2)


        def _agg_segment(group_col: str, sort_by: str = 'return_rate'):

            res = self.user_profile.groupby(group_col, as_index = False).agg(
                users_count = ('user_id', 'count'), 
                return_rate = ('is_two', 'mean')
            )
            res['share_pct'] = (res['users_count']/total_users * 100).round(2)
            res['return_rate'] = (res['return_rate'] * 100).round(2)
            return res.sort_values(by=sort_by, ascending=False).reset_index(drop=True)

        regions_all = _agg_segment('first_region', sort_by='users_count')
        top10_regions = regions_all.head(10).sort_values(by='return_rate', ascending=False).reset_index(drop=True)

        days_df = self.user_profile.groupby(['first_day_num', 'first_day_name'], as_index=False).agg(

            users_count = ('user_id', 'count'),
            return_rate = ('is_two', 'mean')
            )
        
        days_df['share_pct'] = (days_df['users_count']/total_users * 100).round(2)
        days_df['return_rate'] = (days_df['return_rate'] * 100).round(2)
        days_df = days_df.sort_values(by='first_day_num').drop(columns=['first_day_num']).reset_index(drop=True)

        order_behavior = self.user_profile.groupby('is_two').agg(

            users_count = ('user_id', 'count'),
            mean_revenue = ('avg_revenue', 'mean'),
            median_revenue = ('avg_revenue', 'median'),
            mean_tickets = ('avg_tickets', 'mean'),
            median_tickets = ('avg_tickets', 'median')
        ).round(2)

        self.segments = {
        'overall_retention_pct': avg_retention,
        'by_event_type': _agg_segment('first_event_type'),
        'by_device': _agg_segment('first_device'),
        'by_region_top10': top10_regions,
        'by_day_of_week': days_df,
        'by_order_behavior': order_behavior
        }

        return self.segments

    def check_hypotheses(self):

        if self.segments is None:
            self.calculate_retention_by_segments()


        events_df = self.segments['by_event_type'].set_index('first_event_type')
        regions_df = self.segments['by_region_top10']

        sport_ret = events_df.loc['спорт', 'return_rate']
        concert_ret = events_df.loc['концерты', 'return_rate']
        h1_confirmed = bool(sport_ret > concert_ret)

        top_by_users = regions_df.sort_values(by='users_count', ascending=False).iloc[0]['first_region']
        top_by_retention = regions_df.sort_values(by='return_rate', ascending=False).iloc[0]['first_region']
        h2_confirmed = bool(top_by_users == top_by_retention)

        return {
            'hypothesis_1': {
                'confirmed': h1_confirmed, 
                'sport_retention_pct': sport_ret,
                'concert_retention_pct': concert_ret,
                'conclusion': 'Подтверждена' if h1_confirmed else 'Не подтверждена'
            },

            'hypothesis_2': {
                'confirmed': h2_confirmed,
                'largest_region': top_by_users,
                'highest_retention_region': top_by_retention,
                'conclusion': 'Подтверждена' if h2_confirmed else 'Не подтверждена'
            }
    }

    def run_correlation_analysis(self, segmented: bool=True):

        if self.user_profile is None:
            self.build_user_profiles()

        df_corr = self.user_profile.copy()

        if segmented:
            bins=[0, 1, 2, 4, np.inf]
            labels=['1 заказ', '2 заказа', 'от 3 до 4 заказов', 'от 5 и выше']
            df_corr['orders_segment'] = pd.cut(df_corr['orders_count'], bins=bins, labels=labels)
            target_col = 'orders_segment'
            interval_cols = ['avg_revenue', 'avg_tickets']
        else:
            target_col = 'orders_count'
            interval_cols = ['orders_count', 'avg_revenue', 'avg_tickets']

        features = [
            'first_device',
            'first_region',
            'first_event_type',
            'first_day_name',
            'avg_revenue',
            'avg_tickets',
            target_col
        ] 

        return df_corr[features].phik_matrix(interval_cols=interval_cols)


if __name__ == '__main__':

    processor = DataProcessor(
        data_path='data/afisha_orders.csv',
        currency_path='data/final_tickets_tenge_df.csv'
    )

    segments = processor.calculate_retention_by_segments()
    hypotheses = processor.check_hypotheses()
    corr = processor.run_correlation_analysis()
    
    print("Общий Retention:", segments['overall_retention_pct'])
    print("Гипотезы:", hypotheses)
    print("Матрица Phik:\n", corr)
