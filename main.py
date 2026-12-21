from src.processing import DataProcessor 

def main():

    #Инициализация, загрузка, очистка и предобработка данных
    processor = DataProcessor(
        data_path = 'data/afisha_orders.csv',
        currency_path = 'data/final_tickets_tenge_df.csv'
    )

    clean_df = processor.process()

    #Генерация профилей пользователей
    user_profiles = processor.build_user_profiles(filter_outliers=True)

    #Расчет retention по сегментам и проверка гипотез
    segments = processor.calculate_retention_by_segments()
    hypotheses = processor.check_hypotheses()

    #Корреляционный анализ
    corr_matrix = processor.run_correlation_analysis(segmented=True)

        # 5. Вывод итогового отчёта в терминал
    print("=" * 60)
    print("ИТОГОВЫЙ ОТЧЁТ ПО РЕЗУЛЬТАТАМ АНАЛИЗА")
    print("=" * 60)

    print(f"\n1. ОБЪЁМ ДАННЫХ:")
    print(f"   - Заказов после очистки и фильтрации выбросов: {len(clean_df):,}")
    print(f"   - Уникальных пользователей в профилях: {len(user_profiles):,}")
    print(f"   - Общий показатель возвращаемости (Retention 2+ заказа): {segments['overall_retention_pct']}%")

    print("\n2. УДЕРЖАНИЕ ПО КАТЕГОРИЯМ ПЕРВОГО СОБЫТИЯ:")
    print(segments['by_event_type'].to_string(index=False))

    print("\n3. УДЕРЖАНИЕ ПО ТИПУ УСТРОЙСТВА:")
    print(segments['by_device'].to_string(index=False))

    print("\n4. ТОП-10 РЕГИОНОВ ПО КОЛИЧЕСТВУ ПОЛЬЗОВАТЕЛЕЙ (сортировка по Retention):")
    print(segments['by_region_top10'].to_string(index=False))

    print("\n5. УДЕРЖАНИЕ ПО ДНЯМ НЕДЕЛИ ПЕРВОЙ ПОКУПКИ:")
    print(segments['by_day_of_week'].to_string(index=False))

    print("\n6. ПОВЕДЕНИЕ ПОЛЬЗОВАТЕЛЕЙ (0 — один заказ, 1 — два и более):")
    print(segments['by_order_behavior'])

    print("\n7. ПРОВЕРКА ПРОДУКТОВЫХ ГИПОТЕЗ:")
    h1 = hypotheses['hypothesis_1']
    h2 = hypotheses['hypothesis_2']
    print(f"   - Гипотеза 1 (Спорт > Концерты): {h1['conclusion']} "
          f"(Спорт: {h1['sport_retention_pct']}% vs Концерты: {h1['concert_retention_pct']}%)")
    print(f"   - Гипотеза 2 (Крупнейший регион = Лидер по Retention): {h2['conclusion']} "
          f"(Крупнейший: {h2['largest_region']}, Лидер по удержанию: {h2['highest_retention_region']})")

    print("\n8. КОРРЕЛЯЦИЯ С КОЛИЧЕСТВОМ ЗАКАЗОВ (Phik):")
    # Выводим столбец корреляций именно с целевым сегментом заказов
    target_corr = corr_matrix['orders_segment'].drop('orders_segment').sort_values(ascending=False)
    for feature, val in target_corr.items():
        print(f"   - {feature}: {val:.3f}")

    print("\n" + "=" * 60)
    print("Анализ успешно завершён.")


if __name__ == '__main__':
    main()


