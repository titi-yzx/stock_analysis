import akshare as ak
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import requests
import logging
import os
import concurrent.futures
from typing import Optional, List, Dict, Any, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import hashlib
import tushare as ts
import efinance as ef

from stock_analysis.config.config_manager import ConfigManager

class RobustDataFetcher:
    """增强的数据获取类 - 支持多数据源自动切换"""
    
    def __init__(self, config: ConfigManager):
        self.config = config
        self.max_retries = self.config.get('api.max_retries', 5)
        self.timeout = self.config.get('api.timeout', 30)
        self.request_delay = self.config.get('api.request_delay', 0.5)
        self.logger = logging.getLogger(__name__)
        
        # 初始化Tushare（如果配置了token）
        self.tushare_token = self.config.get('api.tushare_token', "")
        if self.tushare_token:
            try:
                ts.set_token(self.tushare_token)
                self.tushare_pro = ts.pro_api()
                self.logger.info("Tushare初始化成功")
            except Exception as e:
                self.logger.warning(f"Tushare初始化失败: {e}")
                self.tushare_pro = None
        else:
            self.tushare_pro = None
        
        # 缓存目录
        self.cache_dir = "data_cache"
        os.makedirs(self.cache_dir, exist_ok=True)
        
        # 数据源使用统计
        self.source_stats = {
            'tushare': {'success': 0, 'fail': 0},
            'akshare_primary': {'success': 0, 'fail': 0},
            'akshare_backup': {'success': 0, 'fail': 0},
            'efinance': {'success': 0, 'fail': 0}
        }
    
    def _get_cache_key(self, func_name: str, *args, **kwargs) -> str:
        """生成缓存键"""
        key_str = f"{func_name}_{args}_{kwargs}"
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def _load_from_cache(self, cache_key: str, cache_duration: int = 3600) -> Optional[pd.DataFrame]:
        """从缓存加载数据"""
        try:
            cache_file = os.path.join(self.cache_dir, f"{cache_key}.pkl")
            if os.path.exists(cache_file):
                # 检查缓存是否过期
                file_time = os.path.getmtime(cache_file)
                if time.time() - file_time < cache_duration:
                    df = pd.read_pickle(cache_file)
                    self.logger.debug(f"从缓存加载数据: {cache_key}")
                    return df
        except Exception as e:
            self.logger.warning(f"加载缓存失败: {e}")
        return None
    
    def _save_to_cache(self, cache_key: str, data: pd.DataFrame):
        """保存数据到缓存"""
        try:
            cache_file = os.path.join(self.cache_dir, f"{cache_key}.pkl")
            data.to_pickle(cache_file)
        except Exception as e:
            self.logger.warning(f"保存缓存失败: {e}")
    
    def fetch_with_retry(self, fetch_func, *args, use_cache: bool = True, 
                        cache_duration: int = 3600, **kwargs):
        """带重试机制和缓存的数据获取"""
        
        # 生成缓存键
        if use_cache:
            cache_key = self._get_cache_key(fetch_func.__name__, *args, **kwargs)
            cached_data = self._load_from_cache(cache_key, cache_duration)
            if cached_data is not None:
                return cached_data
        
        last_exception = None
        
        for attempt in range(self.max_retries):
            try:
                # 添加请求延迟，避免过于频繁的请求
                if attempt > 0:
                    sleep_time = self.request_delay * (2 ** attempt)
                    self.logger.debug(f"第{attempt+1}次重试，等待{sleep_time:.1f}秒...")
                    time.sleep(sleep_time)
                
                result = fetch_func(*args, **kwargs)
                if result is not None and (not hasattr(result, 'empty') or not result.empty):
                    self.logger.debug(f"数据获取成功 (尝试 {attempt+1}/{self.max_retries})")
                    
                    # 保存到缓存
                    if use_cache and hasattr(result, 'to_pickle'):
                        self._save_to_cache(cache_key, result)
                    
                    return result
                else:
                    raise ValueError("返回数据为空")
                    
            except (requests.exceptions.Timeout, 
                   requests.exceptions.ConnectionError,
                   requests.exceptions.RequestException) as e:
                last_exception = e
                if attempt == self.max_retries - 1:
                    self.logger.error(f"数据获取网络错误，已达到最大重试次数: {e}")
                    break
                
            except Exception as e:
                last_exception = e
                self.logger.warning(f"数据获取失败 (尝试 {attempt+1}/{self.max_retries}): {e}")
                if attempt == self.max_retries - 1:
                    break
        
        self.logger.error(f"所有重试均失败，最后错误: {last_exception}")
        return None
    
    def get_source_stats(self) -> Dict[str, Any]:
        """获取数据源使用统计"""
        return self.source_stats.copy()
    
    def reset_source_stats(self):
        """重置数据源统计"""
        for source in self.source_stats:
            self.source_stats[source] = {'success': 0, 'fail': 0}

class MultiSourceDataFetcher:
    """多数据源获取类 - 支持自动切换和负载均衡"""
    
    def __init__(self, config: ConfigManager):
        self.config = config
        self.robust_fetcher = RobustDataFetcher(config)
        self.logger = logging.getLogger(__name__)
        
        # 数据源优先级配置
        self.industry_sources = [
            ("akshare-stock_board_industry_name_em", ak.stock_board_industry_name_em),
            ("akshare-stock_board_industry_name_ths", ak.stock_board_industry_name_ths),
            ("akshare-stock_board_concept_name_em", ak.stock_board_concept_name_em),
            ("akshare-stock_board_concept_name_ths", ak.stock_board_concept_name_ths),
            ("akshare-stock_sector_spot", ak.stock_sector_spot),
        ]
        
        # 股票数据源配置（按优先级排序）
        self.stock_data_sources = [
            ("tushare", self._get_stock_data_tushare),
            ("akshare_primary", self._get_stock_data_akshare_primary),
            ("akshare_backup", self._get_stock_data_akshare_backup),
            ("efinance", self._get_stock_data_efinance)
        ]
    
    def get_industry_data_enhanced(self) -> Optional[pd.DataFrame]:
        """增强版行业数据获取 - 多源融合"""
        all_industry_data = []
        
        for source_name, fetch_func in self.industry_sources:
            try:
                self.logger.info(f"尝试从 {source_name} 获取行业数据...")
                industry_df = self.robust_fetcher.fetch_with_retry(
                    fetch_func, use_cache=True, cache_duration=7200  # 行业数据缓存2小时
                )
                
                if industry_df is not None and not industry_df.empty:
                    self.logger.info(f"成功从 {source_name} 获取行业数据，数据形状: {industry_df.shape}")
                    
                    # 标准化列名和数据
                    standardized_df = self._standardize_industry_data(industry_df, source_name)
                    if standardized_df is not None:
                        all_industry_data.append(standardized_df)
                        
            except Exception as e:
                self.logger.warning(f"从 {source_name} 获取行业数据失败: {e}")
                continue
        
        # 数据融合
        if all_industry_data:
            merged_data = self._merge_industry_data(all_industry_data)
            self.logger.info(f"行业数据融合完成，最终数据形状: {merged_data.shape}")
            return merged_data
        else:
            self.logger.error("所有数据源都无法获取行业数据")
            return None
    
    def _standardize_industry_data(self, df: pd.DataFrame, source_name: str) -> Optional[pd.DataFrame]:
        """标准化行业数据"""
        try:
            # 基础列名映射
            column_mapping = {
                '板块名称': '板块名称',
                '板块代码': '板块代码',
                '涨跌幅': '涨跌幅',
                '涨跌额': '涨跌额',
                '换手率': '换手率',
                '上涨家数': '上涨家数',
                '下跌家数': '下跌家数',
                '平盘家数': '平盘家数',
                '总家数': '总家数',
                '领涨股票': '领涨股票',
                '领涨股票-股票代码': '领涨股票代码',
                '当前价': '最新价',
                '成交量': '成交量',
                '成交额': '成交额'
            }
            
            # 重命名存在的列
            for old_col, new_col in column_mapping.items():
                if old_col in df.columns:
                    df.rename(columns={old_col: new_col}, inplace=True)
            
            # 确保必要的列存在
            if '板块名称' not in df.columns:
                self.logger.warning(f"数据源 {source_name} 缺少板块名称列")
                return None
            
            # 数据清洗
            df = self._clean_industry_data(df)
            
            # 添加数据源标识
            df['数据源'] = source_name
            
            return df
            
        except Exception as e:
            self.logger.warning(f"标准化行业数据失败 {source_name}: {e}")
            return None
    
    def _clean_industry_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """清洗行业数据"""
        try:
            # 移除空值行
            df = df.dropna(subset=['板块名称'])
            
            # 处理数值列
            numeric_columns = ['涨跌幅', '换手率', '上涨家数', '下跌家数', '总家数']
            for col in numeric_columns:
                if col in df.columns:
                    # 移除百分号并转换
                    if df[col].dtype == 'object':
                        df[col] = df[col].str.replace('%', '', regex=False).str.replace('--', '0')
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # 填充缺失值
            df = df.fillna(0)
            
            return df
            
        except Exception as e:
            self.logger.warning(f"清洗行业数据失败: {e}")
            return df
    
    def _merge_industry_data(self, data_list: List[pd.DataFrame]) -> pd.DataFrame:
        """合并多个行业数据源"""
        try:
            if not data_list:
                return pd.DataFrame()
            
            # 使用第一个数据源作为基础
            base_df = data_list[0].copy()
            
            # 如果有多个数据源，进行数据融合
            if len(data_list) > 1:
                # 简单的数据融合策略：取各数据源的平均值
                for additional_df in data_list[1:]:
                    # 这里可以根据需要实现更复杂的数据融合逻辑
                    pass
            
            # 计算综合强度指标
            base_df = self._calculate_comprehensive_strength(base_df)
            
            return base_df
            
        except Exception as e:
            self.logger.error(f"合并行业数据失败: {e}")
            return data_list[0] if data_list else pd.DataFrame()
    
    def _calculate_comprehensive_strength(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算综合强度指标"""
        try:
            weights = self.config.get('analysis.industry_strength_weights', {
                '涨跌幅': 0.5,
                '换手率': 0.3,
                '上涨家数': 0.2
            })
            
            df['强度'] = 0
            total_weight = 0
            
            # 涨跌幅贡献
            if '涨跌幅' in df.columns:
                normalized_change = df['涨跌幅'] / 10  # 标准化到-1到1
                df['强度'] += normalized_change * weights.get('涨跌幅', 0.5)
                total_weight += weights.get('涨跌幅', 0.5)
            
            # 换手率贡献
            if '换手率' in df.columns:
                normalized_turnover = df['换手率'] / 20  # 标准化到0-1
                df['强度'] += normalized_turnover * weights.get('换手率', 0.3)
                total_weight += weights.get('换手率', 0.3)
            
            # 上涨家数贡献
            if '上涨家数' in df.columns and '总家数' in df.columns:
                rise_ratio = df['上涨家数'] / df['总家数']
                df['强度'] += rise_ratio * weights.get('上涨家数', 0.2)
                total_weight += weights.get('上涨家数', 0.2)
            
            # 归一化
            if total_weight > 0:
                df['强度'] = df['强度'] / total_weight
            
            # 确保强度在合理范围内
            df['强度'] = df['强度'].clip(-1, 1)
            
            return df
            
        except Exception as e:
            self.logger.warning(f"计算综合强度失败: {e}")
            df['强度'] = 0.5
            return df
    
    def _get_stock_data_tushare(self, code: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """Tushare数据源 - 高优先级"""
        if self.robust_fetcher.tushare_pro is None:
            return None
            
        try:
            # 确定交易所代码
            if code.startswith(('6', '9', '5')):
                exchange = "SH"
            elif code.startswith(('0', '2', '3')):
                exchange = "SZ"
            elif code.startswith(('4', '8')):
                exchange = "BJ"
            else:
                exchange = "SH"  # 默认
            
            ts_code = f"{code}.{exchange}"
            
            df = self.robust_fetcher.tushare_pro.daily(
                ts_code=ts_code, 
                start_date=start_date, 
                end_date=end_date
            )
            
            if df is not None and not df.empty:
                # 重命名和格式化列
                df.rename(columns={
                    'trade_date': '日期',
                    'open': '开盘',
                    'high': '最高',
                    'low': '最低',
                    'close': '收盘',
                    'vol': '成交量',
                    'amount': '成交额',
                    'pct_chg': '涨跌幅'
                }, inplace=True)
                
                df['日期'] = pd.to_datetime(df['日期'], format='%Y%m%d')
                df['代码'] = code
                
                self.robust_fetcher.source_stats['tushare']['success'] += 1
                self.logger.debug(f"Tushare数据源成功获取 {code} 数据")
                return df
                
        except Exception as e:
            self.robust_fetcher.source_stats['tushare']['fail'] += 1
            self.logger.debug(f"Tushare数据源获取失败 {code}: {e}")
        
        return None
    
    def _get_stock_data_akshare_primary(self, code: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """主要数据源 - akshare stock_zh_a_hist"""
        try:
            df = self.robust_fetcher.fetch_with_retry(
                ak.stock_zh_a_hist, symbol=code, period="daily", 
                start_date=start_date, end_date=end_date, adjust="hfq"
            )
            
            if df is not None and not df.empty:
                # 重命名列以匹配我们的代码
                column_mapping = {
                    '日期': '日期',
                    '开盘': '开盘',
                    '最高': '最高',
                    '最低': '最低',
                    '收盘': '收盘',
                    '成交量': '成交量',
                    '成交额': '成交额',
                    '振幅': '振幅',
                    '涨跌幅': '涨跌幅',
                    '涨跌额': '涨跌额',
                    '换手率': '换手率'
                }
                
                # 只重命名存在的列
                for src_col, dst_col in column_mapping.items():
                    if src_col in df.columns:
                        df.rename(columns={src_col: dst_col}, inplace=True)
                
                df['代码'] = code
                
                self.robust_fetcher.source_stats['akshare_primary']['success'] += 1
                self.logger.debug(f"Akshare主要数据源成功获取 {code} 数据")
                return df
                
        except Exception as e:
            self.robust_fetcher.source_stats['akshare_primary']['fail'] += 1
            self.logger.debug(f"Akshare主要数据源获取失败 {code}: {e}")
        
        return None
    
    def _get_stock_data_akshare_backup(self, code: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """备用数据源 - akshare stock_zh_a_daily"""
        try:
            # 确定市场前缀
            if code.startswith(('6', '9', '5')):
                symbol = f"sh{code}"
            elif code.startswith(('0', '2', '3')):
                symbol = f"sz{code}"
            elif code.startswith(('4', '8')):
                symbol = f"bj{code}"
            else:
                symbol = f"sh{code}"  # 默认沪市
                
            df = self.robust_fetcher.fetch_with_retry(
                ak.stock_zh_a_daily, symbol=symbol, 
                start_date=start_date, end_date=end_date
            )
            
            if df is not None and not df.empty:
                # 重命名列
                column_mapping = {
                    'date': '日期',
                    'open': '开盘',
                    'high': '最高',
                    'low': '最低',
                    'close': '收盘',
                    'volume': '成交量',
                    'amount': '成交额'
                }
                
                for eng_col, cn_col in column_mapping.items():
                    if eng_col in df.columns:
                        df.rename(columns={eng_col: cn_col}, inplace=True)
                
                df['代码'] = code
                
                self.robust_fetcher.source_stats['akshare_backup']['success'] += 1
                self.logger.debug(f"Akshare备用数据源成功获取 {code} 数据")
                return df
                
        except Exception as e:
            self.robust_fetcher.source_stats['akshare_backup']['fail'] += 1
            self.logger.debug(f"Akshare备用数据源获取失败 {code}: {e}")
        
        return None
    
    def _get_stock_data_efinance(self, code: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """备选数据源 - efinance"""
        try:
            df = ef.stock.get_quote_history(code, beg=start_date, end=end_date)
            if df is not None and not df.empty:
                # 重命名列以匹配我们的格式
                column_mapping = {
                    '日期': '日期',
                    '开盘': '开盘',
                    '最高': '最高',
                    '最低': '最低',
                    '收盘': '收盘',
                    '成交量': '成交量',
                    '成交额': '成交额',
                    '振幅': '振幅',
                    '涨跌幅': '涨跌幅',
                    '涨跌额': '涨跌额',
                    '换手率': '换手率'
                }
                
                for src_col, dst_col in column_mapping.items():
                    if src_col in df.columns:
                        df.rename(columns={src_col: dst_col}, inplace=True)
                
                df['代码'] = code
                
                self.robust_fetcher.source_stats['efinance']['success'] += 1
                self.logger.debug(f"Efinance数据源成功获取 {code} 数据")
                return df
                
        except Exception as e:
            self.robust_fetcher.source_stats['efinance']['fail'] += 1
            self.logger.debug(f"Efinance数据源获取失败 {code}: {e}")
        
        return None

class EnhancedDataFetcher:
    """增强的数据获取类（集成多数据源）- 支持自动切换和负载均衡"""
    
    def __init__(self, config: ConfigManager):
        self.config = config
        self.multi_source_fetcher = MultiSourceDataFetcher(config)
        self.robust_fetcher = RobustDataFetcher(config)
        self.logger = logging.getLogger(__name__)
        
        # 缓存系统
        self.stock_name_cache = {}  # 股票名称缓存
        self.industry_stocks_cache = {}  # 行业成分股缓存
        self.stock_data_cache = {}  # 股票数据缓存
        
        # 缓存过期时间（秒）
        self.cache_expiry = {
            'stock_name': 3600 * 24,  # 24小时
            'industry_stocks': 3600 * 6,  # 6小时
            'stock_data': 3600 * 2,  # 2小时
        }
        
        # 数据源轮换控制
        self.current_source_index = 0
        self.source_switch_threshold = self.config.get('api.source_switch_threshold', 10)
        self.consecutive_failures = 0
    
    def validate_and_format_stock_code(self, stock_code: str) -> Optional[str]:
        """验证和标准化股票代码格式 - 增强版"""
        if stock_code is None:
            return None
            
        try:
            # 移除可能的前缀和后缀
            code = str(stock_code).strip().upper()
            
            # 处理不同格式的代码
            if code.startswith(('SH', 'SZ', 'BJ')):
                code = code[2:]
            elif code.startswith(('SHE', 'SZE')):
                code = code[3:]
            
            # 移除可能的后缀
            if '.' in code:
                code = code.split('.')[0]
            
            # 验证代码格式
            if not code.isdigit() or len(code) != 6:
                self.logger.warning(f"股票代码格式不正确: {stock_code} -> {code}")
                return None
            
            # 验证代码有效性（基础验证）
            if not self._is_valid_stock_code(code):
                self.logger.warning(f"股票代码无效: {code}")
                return None
            
            return code
            
        except Exception as e:
            self.logger.warning(f"验证股票代码失败 {stock_code}: {e}")
            return None
    
    def _is_valid_stock_code(self, code: str) -> bool:
        """验证股票代码有效性"""
        try:
            # 基础格式验证
            if len(code) != 6:
                return False
            
            # 根据代码前缀验证
            first_char = code[0]
            if first_char in ['0', '3']:  # 深市
                return True
            elif first_char in ['6']:  # 沪市
                return True
            elif first_char in ['4', '8']:  # 北交所
                return True
            elif first_char in ['7']:  # 科创板
                return True
            else:
                return False
                
        except:
            return False
    
    def get_stock_data(self, stock_code: str, start_date: Optional[str] = None, 
                      end_date: Optional[str] = None, use_cache: bool = True,
                      force_source: Optional[str] = None) -> Optional[pd.DataFrame]:
        """获取单只股票的历史数据（增强版）- 支持多数据源自动切换"""
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=120)).strftime("%Y%m%d")
        if end_date is None:
            end_date = datetime.now().strftime("%Y%m%d")
        
        # 验证股票代码
        valid_code = self.validate_and_format_stock_code(stock_code)
        if valid_code is None:
            return None
        
        # 检查缓存
        cache_key = f"stock_data_{valid_code}_{start_date}_{end_date}"
        if use_cache and cache_key in self.stock_data_cache:
            cache_time, cached_data = self.stock_data_cache[cache_key]
            if time.time() - cache_time < self.cache_expiry['stock_data']:
                self.logger.debug(f"从缓存获取股票数据: {valid_code}")
                return cached_data.copy()
        
        self.logger.info(f"获取股票 {valid_code} 数据，时间范围: {start_date} 至 {end_date}")
        
        # 确定使用的数据源
        if force_source:
            # 强制使用指定数据源
            source_methods = [(force_source, getattr(self.multi_source_fetcher, f"_get_stock_data_{force_source}"))]
        else:
            # 根据当前状态选择数据源
            source_methods = self._select_data_sources()
        
        stock_data = None
        used_source = None
        
        for source_name, data_method in source_methods:
            try:
                stock_data = data_method(valid_code, start_date, end_date)
                if stock_data is not None and not stock_data.empty:
                    used_source = source_name
                    self.consecutive_failures = 0  # 重置连续失败计数
                    break
                else:
                    self.consecutive_failures += 1
            except Exception as e:
                self.logger.debug(f"数据源 {source_name} 失败: {e}")
                self.consecutive_failures += 1
                continue
        
        # 检查是否需要切换数据源
        if self.consecutive_failures >= self.source_switch_threshold:
            self._rotate_data_source()
            self.consecutive_failures = 0
        
        if stock_data is not None and not stock_data.empty:
            # 数据增强处理
            stock_data = self._enhance_stock_data(stock_data, valid_code)
            
            # 更新缓存
            if use_cache:
                self.stock_data_cache[cache_key] = (time.time(), stock_data.copy())
            
            self.logger.info(f"成功获取股票{valid_code}数据 (数据源: {used_source})，数据量: {len(stock_data)} 条")
            return stock_data
        else:
            self.logger.error(f"所有数据源都无法获取股票{valid_code}数据")
            return None
    
    def _select_data_sources(self) -> List[Tuple[str, Any]]:
        """选择数据源（基于优先级和当前状态）"""
        # 基础优先级顺序
        base_sources = [
            ("tushare", self.multi_source_fetcher._get_stock_data_tushare),
            ("akshare_primary", self.multi_source_fetcher._get_stock_data_akshare_primary),
            ("akshare_backup", self.multi_source_fetcher._get_stock_data_akshare_backup),
            ("efinance", self.multi_source_fetcher._get_stock_data_efinance)
        ]
        
        # 如果Tushare不可用，跳过
        if self.robust_fetcher.tushare_pro is None:
            base_sources = [s for s in base_sources if s[0] != "tushare"]
        
        # 轮换数据源起始位置
        rotated_sources = base_sources[self.current_source_index:] + base_sources[:self.current_source_index]
        
        return rotated_sources
    
    def _rotate_data_source(self):
        """轮换数据源"""
        available_sources = 4  # 总数据源数量
        if self.robust_fetcher.tushare_pro is None:
            available_sources -= 1
        
        self.current_source_index = (self.current_source_index + 1) % available_sources
        self.logger.info(f"数据源轮换，当前起始索引: {self.current_source_index}")
    
    def _enhance_stock_data(self, df: pd.DataFrame, stock_code: str) -> pd.DataFrame:
        """增强股票数据 - 添加技术指标和特征"""
        try:
            # 确保必要的列存在
            necessary_columns = ['日期', '开盘', '最高', '最低', '收盘', '成交量']
            missing_columns = [col for col in necessary_columns if col not in df.columns]
            
            if missing_columns:
                self.logger.warning(f"股票数据缺少必要列: {missing_columns}")
                return df
            
            # 数据排序
            df['日期'] = pd.to_datetime(df['日期'])
            df = df.sort_values('日期').reset_index(drop=True)
            
            # 添加股票代码
            df['代码'] = stock_code
            
            # 计算基础技术指标
            df = self._calculate_basic_indicators(df)
            
            # 数据质量检查
            df = self._validate_data_quality(df)
            
            return df
            
        except Exception as e:
            self.logger.warning(f"增强股票数据失败 {stock_code}: {e}")
            return df
    
    def _calculate_basic_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算基础技术指标"""
        try:
            # 移动平均线
            df['MA5'] = df['收盘'].rolling(5).mean()
            df['MA10'] = df['收盘'].rolling(10).mean()
            df['MA20'] = df['收盘'].rolling(20).mean()
            df['MA60'] = df['收盘'].rolling(60).mean()
            
            # 成交量均线
            df['VOLUME_MA5'] = df['成交量'].rolling(5).mean()
            df['VOLUME_MA20'] = df['成交量'].rolling(20).mean()
            
            # 量比
            df['VOLUME_RATIO'] = df['成交量'] / df['VOLUME_MA5']
            
            # 价格变化
            df['PRICE_CHANGE'] = df['收盘'].pct_change()
            df['HIGH_LOW_RATIO'] = (df['最高'] - df['最低']) / df['收盘']
            
            # 简单波动率
            df['VOLATILITY'] = df['PRICE_CHANGE'].rolling(10).std()
            
            return df
            
        except Exception as e:
            self.logger.warning(f"计算技术指标失败: {e}")
            return df
    
    def _validate_data_quality(self, df: pd.DataFrame) -> pd.DataFrame:
        """验证数据质量"""
        try:
            # 检查异常值
            original_len = len(df)
            
            # 移除价格异常的数据
            price_condition = (df['收盘'] > 0) & (df['收盘'] < 10000)  # 假设价格在0-10000之间
            df = df[price_condition]
            
            # 移除成交量异常的数据
            volume_condition = (df['成交量'] >= 0) & (df['成交量'] < 1e12)  # 合理的成交量范围
            df = df[volume_condition]
            
            # 移除重复日期
            df = df.drop_duplicates(subset=['日期'], keep='last')
            
            if len(df) < original_len:
                self.logger.info(f"数据清洗: 移除 {original_len - len(df)} 条异常数据")
            
            return df
            
        except Exception as e:
            self.logger.warning(f"数据质量验证失败: {e}")
            return df
    
    def get_batch_stock_data(self, stock_codes: List[str], start_date: str, 
                           end_date: Optional[str] = None, max_workers: int = 3,
                           use_cache: bool = True) -> Dict[str, pd.DataFrame]:
        """批量获取股票数据，提高效率 - 支持多数据源负载均衡"""
        if end_date is None:
            end_date = datetime.now().strftime("%Y%m%d")
        
        all_data = {}
        successful_count = 0
        failed_count = 0
        
        self.logger.info(f"开始批量获取 {len(stock_codes)} 只股票数据...")
        
        # 数据源负载均衡：将股票代码分配到不同数据源
        source_assignments = self._assign_stocks_to_sources(stock_codes)
        
        # 使用并发请求提高效率，但控制并发数避免被封
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_code = {}
            
            for source_name, codes in source_assignments.items():
                for code in codes:
                    future = executor.submit(
                        self.get_stock_data, code, start_date, end_date, use_cache, source_name
                    )
                    future_to_code[future] = code
            
            for future in as_completed(future_to_code):
                code = future_to_code[future]
                try:
                    data = future.result()
                    if data is not None and len(data) > 10:  # 至少10条有效数据
                        all_data[code] = data
                        successful_count += 1
                    else:
                        failed_count += 1
                        self.logger.debug(f"股票{code}返回空数据或数据不足")
                except Exception as e:
                    failed_count += 1
                    self.logger.warning(f"获取股票{code}数据失败: {e}")
                
                # 进度报告
                total_processed = successful_count + failed_count
                if total_processed % 10 == 0:
                    self.logger.info(f"批量获取进度: {total_processed}/{len(future_to_code)}")
        
        self.logger.info(f"批量获取完成: 成功 {successful_count}, 失败 {failed_count}, 总计 {len(all_data)}")
        
        # 打印数据源使用统计
        stats = self.robust_fetcher.get_source_stats()
        self.logger.info(f"数据源使用统计: {stats}")
        
        return all_data
    
    def _assign_stocks_to_sources(self, stock_codes: List[str]) -> Dict[str, List[str]]:
        """将股票代码分配到不同数据源以实现负载均衡"""
        available_sources = []
        
        # 检查可用的数据源
        if self.robust_fetcher.tushare_pro is not None:
            available_sources.append("tushare")
        available_sources.extend(["akshare_primary", "akshare_backup", "efinance"])
        
        assignments = {source: [] for source in available_sources}
        
        # 简单轮询分配
        for i, code in enumerate(stock_codes):
            source_index = i % len(available_sources)
            source_name = available_sources[source_index]
            assignments[source_name].append(code)
        
        # 记录分配情况
        for source, codes in assignments.items():
            self.logger.debug(f"数据源 {source} 分配了 {len(codes)} 只股票")
        
        return assignments
    
    def get_industry_data(self) -> Optional[pd.DataFrame]:
        """获取行业板块数据"""
        return self.multi_source_fetcher.get_industry_data_enhanced()
    
    def get_industry_stocks(self, industry_name: str, use_cache: bool = True) -> List[str]:
        """获取特定行业的成分股 - 增强版"""
        # 检查缓存
        if use_cache and industry_name in self.industry_stocks_cache:
            cache_time, cached_stocks = self.industry_stocks_cache[industry_name]
            if time.time() - cache_time < self.cache_expiry['industry_stocks']:
                self.logger.debug(f"从缓存获取行业成分股: {industry_name}")
                return cached_stocks.copy()
        
        self.logger.info(f"开始获取行业 '{industry_name}' 的成分股...")
        
        stock_codes = []
        
        for attempt in range(self.config.get('api.max_retries', 3)):
            try:
                # 获取行业数据
                industry_df = self.get_industry_data()
                if industry_df is None:
                    self.logger.error("无法获取行业数据")
                    break
                
                # 查找行业代码
                industry_code = None
                for col in ['板块代码', '代码', 'symbol']:
                    if col in industry_df.columns:
                        matching_rows = industry_df[industry_df['板块名称'] == industry_name]
                        if len(matching_rows) > 0:
                            industry_code = matching_rows[col].iloc[0]
                            break
                
                if industry_code is None:
                    self.logger.warning(f"未找到行业 '{industry_name}' 的代码")
                    break
                
                # 获取行业成分股
                stocks_df = None
                try:
                    stocks_df = self.robust_fetcher.fetch_with_retry(
                        ak.stock_board_industry_cons_em, symbol=str(industry_code)
                    )
                except Exception as e:
                    self.logger.debug(f"第一种方式获取成分股失败: {e}")
                    try:
                        stocks_df = self.robust_fetcher.fetch_with_retry(
                            ak.stock_board_cons_em, symbol=str(industry_code)
                        )
                    except Exception as e2:
                        self.logger.debug(f"第二种方式获取成分股失败: {e2}")
                
                if stocks_df is not None and not stocks_df.empty:
                    # 尝试不同的代码列名
                    for code_col in ['代码', 'symbol', '股票代码']:
                        if code_col in stocks_df.columns:
                            stock_codes = stocks_df[code_col].dropna().unique().tolist()
                            # 验证和格式化股票代码
                            stock_codes = [code for code in stock_codes if self.validate_and_format_stock_code(code) is not None]
                            break
                    
                    if stock_codes:
                        self.logger.info(f"成功获取行业 '{industry_name}' 的 {len(stock_codes)} 只成分股")
                        
                        # 更新缓存
                        if use_cache:
                            self.industry_stocks_cache[industry_name] = (time.time(), stock_codes.copy())
                        
                        return stock_codes[:100]  # 限制数量提高效率
                    else:
                        self.logger.warning(f"行业 '{industry_name}' 成分股数据中未找到有效代码")
                        break
                else:
                    self.logger.warning(f"获取行业 '{industry_name}' 成分股返回空数据")
                    break
                    
            except Exception as e:
                self.logger.error(f"获取行业 '{industry_name}' 成分股失败 (尝试 {attempt+1}): {e}")
                if attempt < self.config.get('api.max_retries', 3) - 1:
                    time.sleep(self.config.get('api.retry_delay', 2) * (2 ** attempt))
        
        self.logger.error(f"获取行业 '{industry_name}' 成分股所有尝试均失败")
        return []  # 返回空列表而不是None，避免中断流程
    
    def get_market_data(self, index_code: str = 'sh000001') -> Optional[pd.DataFrame]:
        """获取市场指数数据 - 增强版"""
        try:
            market_df = self.robust_fetcher.fetch_with_retry(
                ak.stock_zh_index_daily, symbol=index_code
            )
            if market_df is not None and not market_df.empty:
                # 标准化列名
                column_mapping = {
                    'date': '日期',
                    'open': '开盘',
                    'high': '最高', 
                    'low': '最低',
                    'close': '收盘',
                    'volume': '成交量'
                }
                for eng_col, cn_col in column_mapping.items():
                    if eng_col in market_df.columns:
                        market_df.rename(columns={eng_col: cn_col}, inplace=True)
                
                market_df['日期'] = pd.to_datetime(market_df['日期'])
                market_df = market_df.sort_values('日期').reset_index(drop=True)
                
                # 计算市场技术指标
                market_df = self._calculate_basic_indicators(market_df)
                
                self.logger.info(f"成功获取市场指数数据，数据量: {len(market_df)} 条")
                return market_df
            else:
                self.logger.warning("获取市场数据返回空值")
                return None
        except Exception as e:
            self.logger.error(f"获取市场指数数据失败: {e}")
            return None
    
    def get_stock_name(self, stock_code: str) -> str:
        """获取股票名称（带缓存和重试）"""
        valid_code = self.validate_and_format_stock_code(stock_code)
        if valid_code is None:
            return stock_code
            
        # 检查缓存
        if valid_code in self.stock_name_cache:
            cache_time, cached_name = self.stock_name_cache[valid_code]
            if time.time() - cache_time < self.cache_expiry['stock_name']:
                return cached_name
        
        # 从akshare获取
        for attempt in range(3):
            try:
                stock_info = ak.stock_individual_info_em(symbol=valid_code)
                if stock_info is not None and not stock_info.empty:
                    # 查找股票名称
                    for col in ['value', 'item', '名称', '股票名称']:
                        if col in stock_info.columns:
                            name = stock_info[col].iloc[0]
                            if isinstance(name, str) and len(name) > 0 and name != '--':
                                # 更新缓存
                                self.stock_name_cache[valid_code] = (time.time(), name)
                                return name
                
                # 如果上述方法失败，尝试其他接口
                stock_spot = ak.stock_zh_a_spot()
                if stock_spot is not None and not stock_spot.empty:
                    matching_stock = stock_spot[stock_spot['代码'] == valid_code]
                    if not matching_stock.empty and '名称' in matching_stock.columns:
                        name = matching_stock['名称'].iloc[0]
                        if isinstance(name, str) and len(name) > 0:
                            self.stock_name_cache[valid_code] = (time.time(), name)
                            return name
                
                break
            except Exception as e:
                if attempt == 2:
                    self.logger.warning(f"获取股票{valid_code}名称失败: {e}")
                time.sleep(1)
        
        # 如果获取失败，使用代码作为名称并缓存
        self.stock_name_cache[valid_code] = (time.time(), valid_code)
        return valid_code
    
    def get_realtime_quote(self, stock_code: str) -> Optional[Dict[str, Any]]:
        """获取实时行情数据"""
        try:
            valid_code = self.validate_and_format_stock_code(stock_code)
            if valid_code is None:
                return None
            
            # 获取实时数据
            spot_data = ak.stock_zh_a_spot()
            if spot_data is not None and not spot_data.empty:
                matching_stock = spot_data[spot_data['代码'] == valid_code]
                if not matching_stock.empty:
                    return matching_stock.iloc[0].to_dict()
            
            return None
            
        except Exception as e:
            self.logger.warning(f"获取实时行情失败 {stock_code}: {e}")
            return None
    
    def get_source_stats(self) -> Dict[str, Any]:
        """获取数据源使用统计"""
        return self.robust_fetcher.get_source_stats()
    
    def clear_cache(self, cache_type: Optional[str] = None):
        """清理缓存"""
        try:
            if cache_type is None or cache_type == 'stock_name':
                self.stock_name_cache.clear()
            if cache_type is None or cache_type == 'industry_stocks':
                self.industry_stocks_cache.clear()
            if cache_type is None or cache_type == 'stock_data':
                self.stock_data_cache.clear()
            
            self.logger.info("缓存清理完成")
            
        except Exception as e:
            self.logger.error(f"清理缓存失败: {e}")