import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import RandomizedSearchCV, cross_val_predict, KFold
from sklearn.metrics import accuracy_score, roc_curve, auc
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
train_info1 = train_data.info()
train_desc1 = train_data.describe()
test_info = test_data.info()

# 计算缺失值的数量和百分比
missing_data = train_data.isnull().sum()
missing_percentage = (missing_data / len(train_data)) * 100
missing_summary = pd.DataFrame({'缺失值数量': missing_data, '缺失值百分比': missing_percentage})

# 生成每个特征的分布图
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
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
# 保存图像
plt.savefig('feature_distributions.png', dpi=300, bbox_inches='tight')
plt.show()

# 输出缺失值概况和基本描述性统计
missing_summary

# 绘制更多的深度EDA分析图表

# 1. 目标变量 'Transported' 的分布
plt.figure(figsize=(8, 6))
sns.countplot(data=train_data, x='Transported',palette=['#BBFFFF', '#66CDAA'])
plt.title('目标变量 Transported 分布')
plt.xlabel('Transported')
plt.ylabel('数量')
plt.show()

# 2. 'CryoSleep' 和 'Transported' 的关系
plt.figure(figsize=(8, 6))
sns.countplot(data=train_data, x='CryoSleep', hue='Transported', palette=['#BBFFFF', '#66CDAA'])
plt.title('CryoSleep 与 Transported 的关系')
plt.xlabel('CryoSleep')
plt.ylabel('数量')
plt.show()

# 3. 'HomePlanet' 和 'Transported' 的关系
plt.figure(figsize=(8, 6))
sns.countplot(data=train_data, x='HomePlanet', hue='Transported', palette=['#BBFFFF', '#66CDAA'])
plt.title('HomePlanet 与 Transported 的关系')
plt.xlabel('HomePlanet')
plt.ylabel('数量')
plt.show()

# 4. 各特征与目标变量 'Transported' 的关系（例如：年龄与Transported的关系）
plt.figure(figsize=(8, 6))
sns.boxplot(data=train_data, x='Transported', y='Age', palette=['#BBFFFF', '#66CDAA'])
plt.title('年龄与 Transported 的关系')
plt.xlabel('Transported')
plt.ylabel('年龄')
plt.show()

# 5. 资金支出与目标变量的关系（例如：RoomService与Transported的关系）
plt.figure(figsize=(8, 6))
sns.boxplot(data=train_data, x='Transported', y='RoomService', palette=['#BBFFFF', '#66CDAA'])
plt.title('房间服务支出与 Transported 的关系')
plt.xlabel('Transported')
plt.ylabel('房间服务支出')
plt.show()

# 6. 各目的地与目标变量的关系
plt.figure(figsize=(8, 6))
sns.countplot(data=train_data, x='Destination', hue='Transported', palette=['#BBFFFF', '#66CDAA'])
plt.title('目的地与 Transported 的关系')
plt.xlabel('Destination')
plt.ylabel('数量')
plt.show()


# 8. VIP 状态与目标变量的关系
plt.figure(figsize=(8, 6))
sns.countplot(data=train_data, x='VIP', hue='Transported', palette=['#BBFFFF', '#66CDAA'])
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

# 相关矩阵热图（数值型特征之间的关系）
num_features1 = ['Age', 'RoomService', 'FoodCourt', 'Spa',
                'ShoppingMall', 'VRDeck']
T_corr = train_data[num_features1 + ['Transported']].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(T_corr, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('数值型特征之间的相关性矩阵')
plt.show()

# 可视化数值特征与 'VIP' 的关系（热力图）
num_features2 = ['RoomService', 'FoodCourt', 'Spa',
                'ShoppingMall', 'VRDeck']
vip_corr = train_data[num_features2 + ['VIP']].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(vip_corr, annot=True, fmt=".2f", cmap="coolwarm", cbar=True, linewidths=0.5)
plt.title('数值特征与 VIP 的相关性热力图')
plt.show()


# 填补空缺值
def fill_missing_values(df):
    # 填补中位数
    df['Age'] = df['Age'].fillna(df['Age'].median())

    # 填补中位数
    expenditure_features = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    for feature in expenditure_features:
        df[feature] = df[feature].fillna(0)
    return df

train_data = fill_missing_values(train_data)
test_data = fill_missing_values(test_data)

train_data['TotalSpend'] = train_data[['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']].sum(axis=1)
test_data['TotalSpend'] = test_data[['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']].sum(axis=1)

# 基于 'TotalSpend' 设置 'CryoSleep'
train_data['CryoSleep'] = train_data['TotalSpend'] == 0
test_data['CryoSleep'] = test_data['TotalSpend'] == 0

# Feature engineering: Add age group features
def age_group_features(df):
    df['child'] = (df['Age'] <= 12).astype(int)
    df['senior'] = (df['Age'] >= 60).astype(int)
    df['adult'] = ((df['Age'].isna()) | ((df['Age'] > 12) & (df['Age'] <= 59))).astype(int)
    return df

train_data = age_group_features(train_data)
test_data = age_group_features(test_data)

# 设置更大的画布尺寸以更好地显示图表
plt.figure(figsize=(10, 6))

custom_palette = ["#FF9999", "#66B2FF"]  # 红色与蓝色，代表不同状态
sns.kdeplot(
    data=train_data,
    x='Age',
    hue='Transported',
    fill=True,
    common_norm=False,
    palette=custom_palette,  # 使用自定义的颜色列表
    alpha=0.75
)

# 添加标题和标签
plt.title('Transported 的 Age 分布', fontsize=14)
plt.xlabel('Age', fontsize=12)
plt.ylabel('Density', fontsize=12)

# 显示图例
plt.legend(title='Transported')

# 展示图表
plt.show()

# Calculate transported ratio for each age group
age_groups = ['child', 'senior', 'adult']
transported_ratios = {}

for group in age_groups:
    total_count = train_data[group].sum()
    transported_count = train_data[train_data[group] == 1]['Transported'].mean() * total_count
    not_transported_count = total_count - transported_count
    transported_ratios[group] = [not_transported_count, transported_count]

# Plot pie charts
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

colors = ['#ffcccb', '#add8e6']

for ax, group in zip(axes, age_groups):
    ax.pie(transported_ratios[group], labels=['Not Transported', 'Transported'], autopct='%1.1f%%', colors=colors)
    ax.set_title(f'{group.capitalize()} Group Transported Ratio')

plt.tight_layout()
plt.show()

# 简单的特征工程
X_temp = train_data.drop(columns=['Transported', 'Name'])
X_test_temp = test_data.drop(columns=['Name'])

def feature_engineering(df):
    df['Cabin_deck'] = df['Cabin'].apply(lambda x: x.split('/')[0] if pd.notna(x) else 'Unknown')
    df['Cabin_side'] = df['Cabin'].apply(lambda x: x.split('/')[-1] if pd.notna(x) else 'Unknown')
    df['TotalSpend'] = df[['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']].sum(axis=1)
    df['FamilySize'] = df['PassengerId'].str.split('_').str[0].map(
        df['PassengerId'].str.split('_').str[0].value_counts())
    df['RoomService_per_Person'] = df['RoomService'] / (df['FamilySize'] + 1)
    df['FoodCourt_per_Person'] = df['FoodCourt'] / (df['FamilySize'] + 1)
    return df

X_temp = feature_engineering(X_temp)
X_test_temp = feature_engineering(X_test_temp)


# 计算缺失值的数量和百分比
missing_data = X_temp.isnull().sum()
missing_percentage = (missing_data / len(X_temp)) * 100
missing_summary = pd.DataFrame({'缺失值数量': missing_data, '缺失值百分比': missing_percentage})

train_desc2 = X_temp.describe()
train_info2 = X_temp.info()
test_info2 = X_test_temp.info()
# 输出缺失值概况和基本描述性统计
train_desc2,missing_summary

# 生成每个特征的分布图
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
fig.suptitle('训练集各特征分布图', fontsize=16)

# 分布图展示
sns.histplot(X_temp['Age'].dropna(), bins=20, kde=True, ax=axes[0, 0]).set_title('年龄分布')
sns.histplot(X_temp['RoomService'].dropna(), bins=20, kde=True, ax=axes[0, 1]).set_title('房间服务支出分布')
sns.histplot(X_temp['FoodCourt'].dropna(), bins=20, kde=True, ax=axes[0, 2]).set_title('餐厅支出分布')
sns.histplot(X_temp['ShoppingMall'].dropna(), bins=20, kde=True, ax=axes[1, 0]).set_title('购物中心支出分布')
sns.histplot(X_temp['Spa'].dropna(), bins=20, kde=True, ax=axes[1, 1]).set_title('水疗中心支出分布')
sns.histplot(X_temp['VRDeck'].dropna(), bins=20, kde=True, ax=axes[1, 2]).set_title('虚拟现实甲板支出分布')

# 特征之间的关系
sns.scatterplot(data=X_temp, x='Age', y='RoomService', ax=axes[2, 0]).set_title('年龄 vs 房间服务支出')
sns.scatterplot(data=X_temp, x='Age', y='FoodCourt', ax=axes[2, 1]).set_title('年龄 vs 餐厅支出')
sns.scatterplot(data=X_temp, x='Age', y='Spa', ax=axes[2, 2]).set_title('年龄 vs 水疗中心支出')

plt.tight_layout()
plt.subplots_adjust(top=0.9)
# 保存图像
plt.savefig('feature_distributions_after.png', dpi=300, bbox_inches='tight')
plt.show()

# 删除PassengerId 和 Cabin
X = X_temp.drop(columns=['PassengerId', 'Cabin'])
X_test = X_test_temp.drop(columns=['PassengerId', 'Cabin'])

# 预处理：使用 OneHotEncoder 对分类特征进行编码
categorical_features = X.select_dtypes(include=['object']).columns
numeric_features = X.select_dtypes(include=['float64', 'int64']).columns

preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]),
         numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)

X_processed = preprocessor.fit_transform(X)
X_test_processed = preprocessor.transform(X_test)

# 使用 XGBoost 选择特征重要性
xgb_for_selection = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, colsample_bytree=0.8,
                                  subsample=0.8)
xgb_for_selection.fit(X_processed, train_data['Transported'])
select_features = SelectFromModel(xgb_for_selection, threshold="median", prefit=True)
X_selected = select_features.transform(X_processed)
X_test_selected = select_features.transform(X_test_processed)

# 定义基模型（不使用早停）
xgb = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.05, colsample_bytree=0.8, subsample=0.8)
lgbm = LGBMClassifier(n_estimators=100, num_leaves=31, learning_rate=0.05, force_row_wise=True, verbose=-1)
catboost = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=3, verbose=0)
rf = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)
et = ExtraTreesClassifier(n_estimators=100, max_depth=15, random_state=42)
svc = SVC(kernel='rbf', probability=True)
knn = KNeighborsClassifier(n_neighbors=5)

# Stacking 模型
stacking_model = StackingClassifier(
    estimators=[('xgb', xgb), ('lgbm', lgbm), ('catboost', catboost), ('rf', rf), ('et', et), ('svc', svc),
                ('knn', knn)],
    final_estimator=RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
    cv=3,
    n_jobs=-1
)

# 使用 RandomizedSearchCV 进行超参数随机搜索
param_grid = {
    'xgb__learning_rate': [0.05, 0.1],
    'lgbm__num_leaves': [31, 40],
    'catboost__iterations': [50, 100],
    'rf__max_depth': [10, 15],
    'et__max_depth': [10, 15],
    'svc__C': [0.1, 1]
}

# 使用 RandomizedSearchCV 进行超参数调优
grid_search = RandomizedSearchCV(stacking_model, param_distributions=param_grid, n_iter=10, cv=3, verbose=2, n_jobs=-1,
                                 random_state=42)
with parallel_backend('threading'):
    grid_search.fit(X_selected, train_data['Transported'])

# 输出最佳参数和最佳得分
print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best Score: {grid_search.best_score_}")


# 训练并预测
stacking_model = grid_search.best_estimator_
with parallel_backend('threading'):
    stacking_model.fit(X_selected, train_data['Transported'])
# 获取训练集预测概率（为了绘制ROC曲线）
y_train = train_data['Transported']
y_train_pred_proba = stacking_model.predict_proba(X_selected)[:, 1]  # 获取正类的预测概率

# 绘制ROC曲线
fpr, tpr, thresholds = roc_curve(y_train, y_train_pred_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(10, 6))
plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')  # 随机猜测的线
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.show()

test_data['Transported'] = stacking_model.predict(X_test_selected)

# 准备 submission
submission = test_data[['PassengerId', 'Transported']]
submission['Transported'] = submission['Transported'].astype(bool)
submission.to_csv('../data/submission4.csv', index=False)

print("Completed training and saved submission.")
