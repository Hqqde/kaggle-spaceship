import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import RandomizedSearchCV, cross_val_predict, KFold
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import StackingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.utils import parallel_backend
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
# 设置中文字体，避免显示乱码
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置默认字体为黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

warnings.filterwarnings('ignore')

# Load data
train_data = pd.read_csv('../data/train.csv')
test_data = pd.read_csv('../data/test.csv')

# 查看数据的基本信息
train_info = train_data.info()
train_desc = train_data.describe()
test_info = test_data.info()
# 计算缺失值的数量和百分比
missing_data = train_data.isnull().sum()
missing_percentage = (missing_data / len(train_data)) * 100
missing_summary = pd.DataFrame({'缺失值数量': missing_data, '缺失值百分比': missing_percentage})

# 生成每个特征的分布图
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
x = 'Best Score: 0.85228598'
fig.suptitle('训练集各特征分布图', fontsize=16)

# 分布图展示
sns.histplot(train_data['Age'].dropna(), bins=20, kde=True, ax=axes[0, 0]).set_title('年龄分布')
sns.histplot(train_data['RoomService'].dropna(), bins=20, kde=True, ax=axes[0, 1]).set_title('房间服务支出分布')
sns.histplot(train_data['FoodCourt'].dropna(), bins=20, kde=True, ax=axes[0, 2]).set_title('餐厅支出分布')
sns.histplot(train_data['ShoppingMall'].dropna(), bins=20, kde=True, ax=axes[1, 0]).set_title('购物中心支出分布')
sns.histplot(train_data['Spa'].dropna(), bins=20, kde=True, ax=axes[1, 1]).set_title('水疗中心支出分布')
sns.histplot(train_data['VRDeck'].dropna(), bins=20, kde=True, ax=axes[1, 2]).set_title('虚拟现实甲板支出分布')

# 特征之间的关系
sns.scatterplot(data=train_data, x='Age', y='RoomService', ax=axes[2, 0]).set_title('年龄 vs 房间服务支出')
sns.scatterplot(data=train_data, x='Age', y='FoodCourt', ax=axes[2, 1]).set_title('年龄 vs 餐厅支出')
sns.scatterplot(data=train_data, x='Age', y='Spa', ax=axes[2, 2]).set_title('年龄 vs 水疗中心支出')

plt.tight_layout()
plt.subplots_adjust(top=0.9)
plt.show()

# 输出缺失值概况和基本描述性统计
missing_summary, train_desc

# 绘制更多的深度EDA分析图表

# 1. 目标变量 'Transported' 的分布
plt.figure(figsize=(8, 6))
sns.countplot(data=train_data, x='Transported', palette='Set2')
plt.title('目标变量 Transported 分布')
plt.xlabel('Transported')
plt.ylabel('数量')
plt.show()

# 2. 'CryoSleep' 和 'Transported' 的关系
plt.figure(figsize=(8, 6))
sns.countplot(data=train_data, x='CryoSleep', hue='Transported', palette='Set1')
plt.title('CryoSleep 与 Transported 的关系')
plt.xlabel('CryoSleep')
plt.ylabel('数量')
plt.show()

# 3. 'HomePlanet' 和 'Transported' 的关系
plt.figure(figsize=(8, 6))
sns.countplot(data=train_data, x='HomePlanet', hue='Transported', palette='Set1')
plt.title('HomePlanet 与 Transported 的关系')
plt.xlabel('HomePlanet')
plt.ylabel('数量')
plt.show()

# 4. 各特征与目标变量 'Transported' 的关系（例如：年龄与Transported的关系）
plt.figure(figsize=(8, 6))
sns.boxplot(data=train_data, x='Transported', y='Age', palette='Set2')
plt.title('年龄与 Transported 的关系')
plt.xlabel('Transported')
plt.ylabel('年龄')
plt.show()

# 5. 资金支出与目标变量的关系（例如：RoomService与Transported的关系）
plt.figure(figsize=(8, 6))
sns.boxplot(data=train_data, x='Transported', y='RoomService', palette='Set2')
plt.title('房间服务支出与 Transported 的关系')
plt.xlabel('Transported')
plt.ylabel('房间服务支出')
plt.show()

# 6. 各目的地与目标变量的关系
plt.figure(figsize=(8, 6))
sns.countplot(data=train_data, x='Destination', hue='Transported', palette='Set1')
plt.title('目的地与 Transported 的关系')
plt.xlabel('Destination')
plt.ylabel('数量')
plt.show()


# 8. VIP 状态与目标变量的关系
plt.figure(figsize=(8, 6))
sns.countplot(data=train_data, x='VIP', hue='Transported', palette='Set2')
plt.title('VIP 与 Transported 的关系')
plt.xlabel('VIP')
plt.ylabel('数量')
plt.show()

# 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck' 与 Transported 的关系
expenditure_features = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
for feature in expenditure_features:
    plt.figure(figsize=(8, 6))
    sns.boxplot(data=train_data, x='Transported', y=feature, palette='Set2')
    plt.title(f'{feature} 与 Transported 的关系')
    plt.xlabel('Transported')
    plt.ylabel(feature)
    plt.show()

# Cabin 与 Transported 的关系（前20种）
plt.figure(figsize=(12, 8))
sns.countplot(data=train_data, x='Cabin', hue='Transported', palette='Set3', order=train_data['Cabin'].value_counts().index[:20])
plt.title('Cabin 与 Transported 的关系（前20种）')
plt.xlabel('Cabin')
plt.ylabel('数量')
plt.xticks(rotation=45)
plt.show()

# 特征工程: 分解Age
def age_group_features(df):
    df['child'] = (df['Age'] <= 12).astype(int)
    df['senior'] = (df['Age'] >= 60).astype(int)
    df['adult'] = ((df['Age'].isna()) | ((df['Age'] > 12) & (df['Age'] <= 59))).astype(int)
    return df


train_data = age_group_features(train_data)
test_data = age_group_features(test_data)

# Age 和 Transported的关系
plt.figure(figsize=(8, 6))
sns.countplot(data=train_data, x='child', hue='Transported', palette='Set1')
plt.title('Child (0-12 years) 与 Transported 的关系')
plt.xlabel('Child')
plt.ylabel('数量')
plt.show()

plt.figure(figsize=(8, 6))
sns.countplot(data=train_data, x='senior', hue='Transported', palette='Set1')
plt.title('Senior (60-80 years) 与 Transported 的关系')
plt.xlabel('Senior')
plt.ylabel('数量')
plt.show()

plt.figure(figsize=(8, 6))
sns.countplot(data=train_data, x='adult', hue='Transported', palette='Set1')
plt.title('Adult (12-59 years or Unknown) 与 Transported 的关系')
plt.xlabel('Adult')
plt.ylabel('数量')
plt.show()

# 分析 'HomePlanet' 和 'Transported' 的关系
sns.countplot(data=train_data, x='Destination', hue='Transported', palette='Set1')
plt.title('家园星球与是否被传送的关系', fontsize=16)
plt.xlabel('HomePlanet')
plt.ylabel('数量')
plt.show()