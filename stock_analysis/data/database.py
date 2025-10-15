import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from typing import Optional, List, Dict, Any
import json

from stock_analysis.config.config_manager import ConfigManager

class StockDatabase:
    """增强版股票数据库管理类 - 支持更多分析功能和性能优化"""
    
    def __init__(self, config: ConfigManager):
        self.config = config
        self.db_path = self.config.get('database.path', 'stock_management.db')
        self.max_connections = self.config.get('database.max_connections', 10)
        self.logger = logging.getLogger(__name__)
        self.init_database()
        
    def init_database(self):
        """初始化数据库表结构"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # 创建推荐股票表
            cursor.execute('''
            CREATE TABLE IF NOT EXISTS recommended_stocks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                stock_code TEXT NOT NULL,
                stock_name TEXT NOT NULL,
                dragon_type TEXT NOT NULL,
                score REAL NOT NULL,
                price REAL NOT NULL,
                pct_change REAL NOT NULL,
                volume_ratio REAL NOT NULL,
                industry TEXT,
                market_cap REAL,
                fundamental_score REAL,
                technical_score REAL,
                is_multiple INTEGER DEFAULT 0,
                analysis_data TEXT,  -- JSON格式的详细分析数据
                created_time TEXT NOT NULL,
                UNIQUE(date, stock_code)
            )
            ''')
            
            # 创建股价追踪表
            cursor.execute('''
            CREATE TABLE IF NOT EXISTS price_tracking (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                stock_code TEXT NOT NULL,
                track_date TEXT NOT NULL,
                price REAL NOT NULL,
                pct_change REAL NOT NULL,
                volume REAL,
                turnover_rate REAL,
                amplitude REAL,  -- 振幅
                created_time TEXT NOT NULL,
                FOREIGN KEY (stock_code) REFERENCES recommended_stocks (stock_code),
                UNIQUE(stock_code, track_date)
            )
            ''')
            
            # 创建性能指标表
            cursor.execute('''
            CREATE TABLE IF NOT EXISTS performance_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                metric_date TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                metric_value REAL NOT NULL,
                metric_type TEXT,  -- daily, weekly, monthly
                created_time TEXT NOT NULL,
                UNIQUE(metric_date, metric_name, metric_type)
            )
            ''')
            
            # 创建行业分析表
            cursor.execute('''
            CREATE TABLE IF NOT EXISTS industry_analysis (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_date TEXT NOT NULL,
                industry_name TEXT NOT NULL,
                industry_strength REAL NOT NULL,
                dragon_count INTEGER NOT NULL,
                avg_score REAL NOT NULL,
                top_stocks TEXT,  -- JSON格式的龙头股列表
                created_time TEXT NOT NULL,
                UNIQUE(analysis_date, industry_name)
            )
            ''')
            
            # 创建市场情绪表
            cursor.execute('''
            CREATE TABLE IF NOT EXISTS market_sentiment (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_date TEXT NOT NULL,
                sentiment_score REAL NOT NULL,
                market_cycle TEXT NOT NULL,
                advice TEXT NOT NULL,
                indicators TEXT,  -- JSON格式的详细指标
                created_time TEXT NOT NULL,
                UNIQUE(analysis_date)
            )
            ''')
            
            self._add_missing_columns(cursor)                                 
            # 创建索引以提高查询性能
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_recommended_stocks_date ON recommended_stocks(date)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_recommended_stocks_code ON recommended_stocks(stock_code)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_price_tracking_code_date ON price_tracking(stock_code, track_date)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_performance_metrics_date ON performance_metrics(metric_date)')
            
            conn.commit()
            conn.close()
            self.logger.info("数据库初始化完成")
        except Exception as e:
            self.logger.error(f"数据库初始化失败: {e}")
            raise

    def _add_missing_columns(self, cursor):
        """添加缺失的列到表结构中"""
        try:
            # 检查并添加缺失的列到 recommended_stocks 表
            cursor.execute("PRAGMA table_info(recommended_stocks)")
            existing_columns = [column[1] for column in cursor.fetchall()]
            
            missing_columns = []
            if 'industry' not in existing_columns:
                missing_columns.append('industry')
            if 'market_cap' not in existing_columns:
                missing_columns.append('market_cap')
            if 'fundamental_score' not in existing_columns:
                missing_columns.append('fundamental_score')
            if 'technical_score' not in existing_columns:
                missing_columns.append('technical_score')
            if 'is_multiple' not in existing_columns:
                missing_columns.append('is_multiple')
            if 'analysis_data' not in existing_columns:
                missing_columns.append('analysis_data')
            
            for column in missing_columns:
                if column in ['industry', 'analysis_data']:
                    cursor.execute(f"ALTER TABLE recommended_stocks ADD COLUMN {column} TEXT")
                elif column == 'is_multiple':
                    cursor.execute(f"ALTER TABLE recommended_stocks ADD COLUMN {column} INTEGER DEFAULT 0")
                else:
                    cursor.execute(f"ALTER TABLE recommended_stocks ADD COLUMN {column} REAL")
                
                self.logger.info(f"已添加缺失列: {column}")
                
        except Exception as e:
            self.logger.warning(f"添加缺失列时出错: {e}")                                           
    def _get_connection(self):
        """获取数据库连接"""
        return sqlite3.connect(self.db_path)

    def add_recommended_stocks(self, date: str, stocks_df: pd.DataFrame) -> bool:
        """添加推荐股票到数据库"""
        if stocks_df is None or len(stocks_df) == 0:
            self.logger.warning("没有推荐股票可添加到数据库")
            return False
            
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            inserted_count = 0
            
            for _, row in stocks_df.iterrows():
                # 检查股票是否已存在
                cursor.execute(
                    "SELECT COUNT(*) FROM recommended_stocks WHERE stock_code = ?", 
                    (row['代码'],)
                )
                count = cursor.fetchone()[0]
                is_multiple = 1 if count > 0 else 0
                
                # 提取分析数据
                analysis_data = row.get('龙头分析', {})
                analysis_json = json.dumps(analysis_data, ensure_ascii=False) if analysis_data else '{}'
                
                # 插入或更新记录
                cursor.execute('''
                INSERT OR REPLACE INTO recommended_stocks 
                (date, stock_code, stock_name, dragon_type, score, price, pct_change, volume_ratio, 
                 industry, fundamental_score, technical_score, is_multiple, analysis_data, created_time)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    date, 
                    row['代码'], 
                    row.get('名称', ''),
                    row.get('类型', ''),
                    row.get('得分', 0),
                    row.get('最新价', 0),
                    row.get('涨跌幅', 0),
                    row.get('成交量比', 0),
                    row.get('行业', ''),
                    analysis_data.get('fundamental_score', 0),
                    analysis_data.get('technical_score', 0),
                    is_multiple,
                    analysis_json,
                    current_time
                ))
                inserted_count += 1
            
            conn.commit()
            conn.close()
            self.logger.info(f"成功添加/更新 {inserted_count} 只推荐股票到数据库")
            return True
        except Exception as e:
            self.logger.error(f"添加推荐股票到数据库失败: {e}")
            return False

    def get_tracking_data(self, days: int = 30, stock_codes: List[str] = None) -> Optional[pd.DataFrame]:
        """获取追踪数据"""
        try:
            conn = self._get_connection()
            
            if stock_codes:
                placeholders = ','.join(['?'] * len(stock_codes))
                query = f"""
                SELECT * FROM price_tracking 
                WHERE track_date >= date('now', '-{days} days') 
                AND stock_code IN ({placeholders})
                ORDER BY track_date DESC
                """
                tracking_data = pd.read_sql_query(query, conn, params=stock_codes)
            else:
                query = f"""
                SELECT * FROM price_tracking 
                WHERE track_date >= date('now', '-{days} days')
                ORDER BY track_date DESC
                """
                tracking_data = pd.read_sql_query(query, conn)
            
            conn.close()
            return tracking_data
        except Exception as e:
            self.logger.error(f"获取追踪数据失败: {e}")
            return None

    def add_price_tracking(self, stock_code: str, price_data: Dict[str, Any]) -> bool:
        """添加股价追踪记录"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            track_date = datetime.now().strftime("%Y-%m-%d")
            
            cursor.execute('''
            INSERT OR REPLACE INTO price_tracking 
            (stock_code, track_date, price, pct_change, volume, turnover_rate, amplitude, created_time)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                stock_code,
                track_date,
                price_data.get('price', 0),
                price_data.get('pct_change', 0),
                price_data.get('volume', 0),
                price_data.get('turnover_rate', 0),
                price_data.get('amplitude', 0),
                current_time
            ))
            
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            self.logger.error(f"添加股价追踪失败: {e}")
            return False

    def get_performance_stats(self, days: int = 30) -> Dict[str, Any]:
        """获取性能统计"""
        try:
            conn = self._get_connection()
            
            # 获取推荐股票表现
            query = f"""
            SELECT rs.stock_code, rs.stock_name, rs.score, rs.dragon_type,
                   pt.track_date, pt.pct_change, pt.price
            FROM recommended_stocks rs
            LEFT JOIN price_tracking pt ON rs.stock_code = pt.stock_code
            WHERE pt.track_date >= date('now', '-{days} days')
            ORDER BY rs.score DESC, pt.track_date DESC
            """
            
            performance_data = pd.read_sql_query(query, conn)
            conn.close()
            
            if performance_data.empty:
                return {'error': '没有足够的数据进行性能分析'}
            
            # 计算各项统计指标
            stats = {
                'total_recommendations': len(performance_data['stock_code'].unique()),
                'avg_daily_return': performance_data['pct_change'].mean(),
                'win_rate': (performance_data['pct_change'] > 0).mean() * 100,
                'best_performer': self._find_best_performer(performance_data),
                'dragon_type_performance': self._analyze_dragon_type_performance(performance_data),
                'score_vs_performance': self._analyze_score_performance_correlation(performance_data)
            }
            
            return stats
        except Exception as e:
            self.logger.error(f"获取性能统计失败: {e}")
            return {'error': str(e)}

    def _find_best_performer(self, performance_data: pd.DataFrame) -> Dict[str, Any]:
        """找出表现最好的股票"""
        if performance_data.empty:
            return {}
        
        best_stock = performance_data.loc[performance_data['pct_change'].idxmax()]
        return {
            'stock_code': best_stock['stock_code'],
            'stock_name': best_stock['stock_name'],
            'max_return': best_stock['pct_change'],
            'dragon_type': best_stock['dragon_type']
        }

    def _analyze_dragon_type_performance(self, performance_data: pd.DataFrame) -> Dict[str, Any]:
        """分析不同类型龙头股的表现"""
        if performance_data.empty:
            return {}
        
        type_performance = performance_data.groupby('dragon_type')['pct_change'].agg([
            'mean', 'std', 'count'
        ]).round(2)
        
        return type_performance.to_dict()

    def _analyze_score_performance_correlation(self, performance_data: pd.DataFrame) -> Dict[str, Any]:
        """分析得分与表现的相关性"""
        if performance_data.empty:
            return {}
        
        # 计算每个股票的平均收益
        stock_performance = performance_data.groupby('stock_code').agg({
            'pct_change': 'mean',
            'score': 'first'
        }).reset_index()
        
        correlation = stock_performance['score'].corr(stock_performance['pct_change'])
        
        return {
            'correlation': round(correlation, 3),
            'interpretation': '正相关' if correlation > 0 else '负相关' if correlation < 0 else '无相关'
        }

    def save_industry_analysis(self, date: str, industry_data: Dict[str, Any]) -> bool:
        """保存行业分析结果"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            for industry_name, data in industry_data.items():
                top_stocks_json = json.dumps(data.get('top_stocks', []), ensure_ascii=False)
                
                cursor.execute('''
                INSERT OR REPLACE INTO industry_analysis 
                (analysis_date, industry_name, industry_strength, dragon_count, avg_score, top_stocks, created_time)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (
                    date,
                    industry_name,
                    data.get('strength', 0),
                    data.get('dragon_count', 0),
                    data.get('avg_score', 0),
                    top_stocks_json,
                    current_time
                ))
            
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            self.logger.error(f"保存行业分析失败: {e}")
            return False

    def save_market_sentiment(self, date: str, sentiment_data: Dict[str, Any]) -> bool:
        """保存市场情绪分析"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            indicators_json = json.dumps(sentiment_data.get('indicators', {}), ensure_ascii=False)
            
            cursor.execute('''
            INSERT OR REPLACE INTO market_sentiment 
            (analysis_date, sentiment_score, market_cycle, advice, indicators, created_time)
            VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                date,
                sentiment_data.get('sentiment_score', 0),
                sentiment_data.get('market_cycle', '未知'),
                sentiment_data.get('advice', ''),
                indicators_json,
                current_time
            ))
            
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            self.logger.error(f"保存市场情绪失败: {e}")
            return False

    def get_historical_recommendations(self, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """获取历史推荐记录"""
        try:
            conn = self._get_connection()
            
            query = """
            SELECT * FROM recommended_stocks 
            WHERE date BETWEEN ? AND ?
            ORDER BY date DESC, score DESC
            """
            
            recommendations = pd.read_sql_query(query, conn, params=[start_date, end_date])
            conn.close()
            return recommendations
        except Exception as e:
            self.logger.error(f"获取历史推荐失败: {e}")
            return None

    def cleanup_old_data(self, days_to_keep: int = 365) -> bool:
        """清理旧数据"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cutoff_date = (datetime.now() - timedelta(days=days_to_keep)).strftime("%Y-%m-%d")
            
            # 清理旧数据
            cursor.execute("DELETE FROM recommended_stocks WHERE date < ?", (cutoff_date,))
            cursor.execute("DELETE FROM price_tracking WHERE track_date < ?", (cutoff_date,))
            cursor.execute("DELETE FROM performance_metrics WHERE metric_date < ?", (cutoff_date,))
            cursor.execute("DELETE FROM industry_analysis WHERE analysis_date < ?", (cutoff_date,))
            cursor.execute("DELETE FROM market_sentiment WHERE analysis_date < ?", (cutoff_date,))
            
            # 清理后执行VACUUM以释放空间
            cursor.execute("VACUUM")
            
            conn.commit()
            conn.close()
            
            self.logger.info(f"成功清理 {days_to_keep} 天前的数据")
            return True
        except Exception as e:
            self.logger.error(f"清理旧数据失败: {e}")
            return False

    def get_database_stats(self) -> Dict[str, Any]:
        """获取数据库统计信息"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            stats = {}
            
            # 各表记录数
            tables = ['recommended_stocks', 'price_tracking', 'performance_metrics', 
                     'industry_analysis', 'market_sentiment']
            
            for table in tables:
                cursor.execute(f"SELECT COUNT(*) FROM {table}")
                stats[f'{table}_count'] = cursor.fetchone()[0]
            
            # 数据库大小
            cursor.execute("SELECT page_count * page_size as size FROM pragma_page_count(), pragma_page_size()")
            stats['database_size_mb'] = round(cursor.fetchone()[0] / (1024 * 1024), 2)
            
            # 最新数据日期
            cursor.execute("SELECT MAX(date) FROM recommended_stocks")
            stats['latest_recommendation_date'] = cursor.fetchone()[0]
            
            conn.close()
            return stats
        except Exception as e:
            self.logger.error(f"获取数据库统计失败: {e}")
            return {}