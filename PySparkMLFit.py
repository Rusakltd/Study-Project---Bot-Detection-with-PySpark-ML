import operator
import argparse

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
from pyspark.sql import SparkSession
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.classification import GBTClassifier

MODEL_PATH = 'spark_ml_model'
LABEL_COL = 'is_bot'


def process(spark, data_path, model_path):
    """
    Основной процесс задачи.

    :param spark: SparkSession
    :param data_path: путь до датасета
    :param model_path: путь сохранения обученной модели
    """
    # 1. Загрузим данные
    df = spark.read.parquet(data_path)

    # 2. Индексация категориальных признаков
    user_type_indexer = StringIndexer(
        inputCol='user_type', outputCol='user_type_idx', handleInvalid='keep'
    )
    platform_indexer = StringIndexer(
        inputCol='platform', outputCol='platform_idx', handleInvalid='keep'
    )

    # 3. Векторизация признаков
    feature_cols = [
        'duration', 'item_info_events', 'select_item_events',
        'make_order_events', 'events_per_min',
        'user_type_idx', 'platform_idx'
    ]
    assembler = VectorAssembler(inputCols=feature_cols, outputCol='features')

    # 4. Модель
    rf = RandomForestClassifier(labelCol=LABEL_COL, featuresCol='features', seed=42)

    # 5. Грид гиперпараметров
    paramGrid = ParamGridBuilder() \
        .addGrid(rf.maxDepth, [3, 5, 7]) \
        .addGrid(rf.numTrees, [20, 50]) \
        .build()

    # 6. Оценка и кросс-валидация
    evaluator = MulticlassClassificationEvaluator(labelCol=LABEL_COL, metricName='f1')

    pipeline = Pipeline(stages=[
        user_type_indexer,
        platform_indexer,
        assembler,
        rf
    ])

    cv = CrossValidator(
        estimator=pipeline,
        estimatorParamMaps=paramGrid,
        evaluator=evaluator,
        numFolds=3
    )

    # 7. Обучение
    model = cv.fit(df)

    # 8. Сохранение
    model.bestModel.write().overwrite().save(model_path)


def main(data_path, model_path):
    spark = _spark_session()
    process(spark, data_path, model_path)


def _spark_session():
    """
    Создание SparkSession.

    :return: SparkSession
    """
    return SparkSession.builder.appName('PySparkMLFitJob').getOrCreate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default='session-stat.parquet', help='Please set datasets path.')
    parser.add_argument('--model_path', type=str, default=MODEL_PATH, help='Please set model path.')
    args = parser.parse_args()
    data_path = args.data_path
    model_path = args.model_path
    main(data_path, model_path)
