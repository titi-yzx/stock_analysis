#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import logging
import warnings
from datetime import datetime, timedelta
import pandas as pd
import akshare as ak
import numpy as np

# 禁用警告
warnings.filterwarnings('ignore')

# 设置环境变量禁用进度条
os.environ["AKSHARE_PROGRESS"] = "false"

# 导入自定义模块
from stock_analysis.config.config_manager import ConfigManager
from stock_analysis.data.data_fetcher import EnhancedDataFetcher
from stock_analysis.data.database import StockDatabase
from stock_analysis.analysis.technical_analyzer import AdvancedTechnicalAnalyzer
from stock_analysis.analysis.fundamental_analyzer import FundamentalAnalyzer
from stock_analysis.analysis.dragon_analyzer import AdvancedDragonAnalyzer
from stock_analysis.analysis.market_analyzer import MarketCycleAnalyzer
from stock_analysis.risk.risk_manager import AdvancedRiskManagementSystem
from stock_analysis.visualization.report_visualizer import ReportVisualizer
from stock_analysis.utils.dragon_utils import (check_space_dragon, check_intraday_dragon, check_steady_dragon,calculate_score, is_limit_up, get_dragon_type, get_stock_name,check_trend_dragon)

class AdvancedDragonSelector:
    """高级龙头选股器"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
    def setup_logging(self):
        """配置日志系统"""
        log_level = getattr(logging, self.config.get('logging.level', 'INFO').upper())
        log_file = self.config.get('logging.file_path', 'logs/stock_analysis.log')
        
        # 确保日志文件路径有效
        if not log_file or log_file.strip() == '':
            log_file = 'logs/stock_analysis.log'
        
        # 创建日志目录
        log_dir = os.path.dirname(log_file)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)
        
        # 配置日志
        logger = logging.getLogger()
        logger.setLevel(log_level)
        
        # 清除已有的处理器
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
        
        # 创建格式化器
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        # 文件处理器
        try:
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except Exception as e:
            print(f"无法创建文件日志处理器: {e}")
        
        # 控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        return logging.getLogger(__name__)

    def intelligent_dragon_screening(self, data_fetcher, industry_stocks, industry_strength, 
                                   dragon_analyzer, market_data, industry_data):
        """智能龙头筛选 - 多维度动态评估"""
        results = []
        
        if not industry_stocks:
            self.logger.warning("行业成分股为空，跳过该行业")
            return pd.DataFrame(results)
        
        self.logger.info(f"开始智能动态筛选 {len(industry_stocks)} 只行业成分股...")
        
        # 从配置获取参数
        max_stocks = self.config.get('analysis.max_stocks_per_industry', 50)
        pre_screen_enabled = self.config.get('analysis.pre_screen_enabled', True)
        
        # 动态调整分析数量
        if len(industry_stocks) <= 30:
            analyzed_stocks = industry_stocks
            self.logger.info(f"股票数量较少({len(industry_stocks)})，进行完整分析")
        else:
            # 使用智能预筛选
            self.logger.info(f"股票数量较多({len(industry_stocks)})，进行智能预筛选")
            pre_screened_stocks = self.intelligent_pre_screen(data_fetcher, industry_stocks, max_stocks)
            analyzed_stocks = pre_screened_stocks
        
        self.logger.info(f"实际分析 {len(analyzed_stocks)} 只股票")
        
        # 详细分析选中的股票
        detailed_results = self.analyze_stocks_in_detail(
            data_fetcher, analyzed_stocks, industry_strength, 
            dragon_analyzer, market_data, industry_data
        )
        
        # 对未选中的股票进行快速扫描，防止漏网之鱼
        if len(analyzed_stocks) < len(industry_stocks):
            remaining_stocks = list(set(industry_stocks) - set(analyzed_stocks))
            self.logger.info(f"对剩余的 {len(remaining_stocks)} 只股票进行快速扫描...")
            quick_results = self.quick_scan_stocks(
                data_fetcher, remaining_stocks, industry_strength
            )
            detailed_results.extend(quick_results)
        
        # 转换为DataFrame并去重
        if detailed_results:
            results_df = pd.DataFrame(detailed_results)
            results_df = results_df.drop_duplicates(subset=['代码'], keep='first')
            
            # 按得分排序
            results_df = results_df.sort_values('得分', ascending=False)
            
            self.logger.info(f"最终筛选出 {len(results_df)} 只候选龙头股")
            return results_df
        else:
            return pd.DataFrame()
            
    def intelligent_pre_screen(self, data_fetcher, stock_codes, max_analyze):
        """智能预筛选 - 多维度评估"""
        scored_stocks = []
        
        self.logger.info("开始智能预筛选...")
        
        for i, stock_code in enumerate(stock_codes):
            if len(scored_stocks) >= max_analyze * 3:  # 预筛选数量放宽
                break
                
            valid_code = data_fetcher.validate_and_format_stock_code(stock_code)
            if valid_code is None:
                continue
                
            try:
                # 获取基础数据进行快速分析
                stock_data = data_fetcher.get_stock_data(
                    valid_code, 
                    start_date=(datetime.now() - timedelta(days=30)).strftime("%Y%m%d")
                )
                
                if stock_data is None or len(stock_data) < 10:
                    continue
                    
                # 多维度快速评分
                score_breakdown = self.quick_multi_dimension_score(stock_data)
                total_score = score_breakdown['total_score']
                
                # 记录得分详情
                scored_stocks.append({
                    'code': valid_code,
                    'total_score': total_score,
                    'breakdown': score_breakdown
                })
                    
            except Exception as e:
                self.logger.debug(f"预筛选股票 {stock_code} 时出错: {e}")
                continue
        
        # 多种排序策略，确保覆盖不同类型的龙头
        selected_stocks = self.multi_strategy_selection(scored_stocks, max_analyze)
        
        self.logger.info(f"智能预筛选完成，从 {len(scored_stocks)} 只股票中选出 {len(selected_stocks)} 只")
        return selected_stocks
        
    def quick_multi_dimension_score(self, stock_data):
        """多维度快速评分"""
        if len(stock_data) < 10:
            return {'total_score': 0}
        
        latest = stock_data.iloc[-1]
        score_details = {}
        
        # 1. 动量得分 (30%)
        momentum_score = self.calculate_momentum_score(stock_data)
        score_details['momentum'] = momentum_score
        
        # 2. 资金得分 (25%)
        capital_score = self.calculate_capital_score(stock_data)
        score_details['capital'] = capital_score
        
        # 3. 趋势得分 (20%)
        trend_score = self.calculate_trend_score(stock_data)
        score_details['trend'] = trend_score
        
        # 4. 波动得分 (15%)
        volatility_score = self.calculate_volatility_score(stock_data)
        score_details['volatility'] = volatility_score
        
        # 5. 相对强度得分 (10%)
        relative_strength_score = self.calculate_relative_strength_score(stock_data)
        score_details['relative_strength'] = relative_strength_score
        
        # 加权总分
        weights = self.config.get('pre_screen.weights', {
            'momentum': 0.3,
            'capital': 0.25,
            'trend': 0.2,
            'volatility': 0.15,
            'relative_strength': 0.1
        })
        
        total_score = (
            momentum_score * weights['momentum'] +
            capital_score * weights['capital'] +
            trend_score * weights['trend'] +
            volatility_score * weights['volatility'] +
            relative_strength_score * weights['relative_strength']
        ) * 100  # 转换为百分制
        
        score_details['total_score'] = total_score
        return score_details
        
    def calculate_momentum_score(self, stock_data):
        """计算动量得分"""
        if len(stock_data) < 5:
            return 0
        
        try:
            # 近期涨幅
            price_5 = stock_data['收盘'].iloc[-5]
            price_current = stock_data['收盘'].iloc[-1]
            recent_return = (price_current / price_5 - 1) * 100
            
            # 连板情况
            limit_up_count = 0
            for i in range(1, min(6, len(stock_data))):
                if is_limit_up(stock_data.iloc[-i]):
                    limit_up_count += 1
            
            # 动量得分
            momentum_score = (
                min(abs(recent_return), 30) / 30 * 0.7 +  # 涨幅权重70%
                min(limit_up_count, 5) / 5 * 0.3          # 连板权重30%
            )
            
            return max(0, min(1, momentum_score))
        except Exception as e:
            self.logger.debug(f"计算动量得分失败: {e}")
            return 0

    def calculate_capital_score(self, stock_data):
        """计算资金得分"""
        if len(stock_data) < 5:
            return 0
        
        try:
            # 量比
            vol_ma5 = stock_data['成交量'].rolling(5).mean().iloc[-1]
            current_volume = stock_data['成交量'].iloc[-1]
            volume_ratio = current_volume / vol_ma5 if vol_ma5 > 0 else 1
            
            # 资金流入估算
            price_change = (stock_data['收盘'].iloc[-1] / stock_data['收盘'].iloc[-2] - 1) * 100
            capital_flow = price_change * np.log(current_volume + 1) / 100
            
            capital_score = (
                min(volume_ratio, 3) / 3 * 0.6 +           # 量比权重60%
                min(abs(capital_flow), 5) / 5 * 0.4 * (1 if capital_flow > 0 else 0.5)  # 资金流权重40%
            )
            
            return max(0, min(1, capital_score))
        except Exception as e:
            self.logger.debug(f"计算资金得分失败: {e}")
            return 0
            
    def calculate_trend_score(self, stock_data):
        """计算趋势得分"""
        if len(stock_data) < 20:
            return 0.5
        
        try:
            # 均线排列
            ma5 = stock_data['收盘'].rolling(5).mean().iloc[-1]
            ma20 = stock_data['收盘'].rolling(20).mean().iloc[-1]
            
            # 趋势强度
            above_ma20 = (stock_data['收盘'] > stock_data['收盘'].rolling(20).mean()).iloc[-10:].mean()
            
            trend_score = (
                (1 if ma5 > ma20 else 0.3) * 0.6 +    # 均线排列权重60%
                above_ma20 * 0.4                       # 趋势强度权重40%
            )
            
            return max(0, min(1, trend_score))
        except Exception as e:
            self.logger.debug(f"计算趋势得分失败: {e}")
            return 0.5

    def calculate_volatility_score(self, stock_data):
        """计算波动得分（越低波动越好）"""
        if len(stock_data) < 10:
            return 0.5
        
        try:
            returns = stock_data['收盘'].pct_change().dropna()
            if len(returns) == 0:
                return 0.5
            
            volatility = returns.std()
            
            # 波动率越低得分越高
            volatility_score = 1 - min(volatility, 0.05) / 0.05
            
            return max(0, min(1, volatility_score))
        except Exception as e:
            self.logger.debug(f"计算波动得分失败: {e}")
            return 0.5

    def calculate_relative_strength_score(self, stock_data):
        """计算相对强度得分"""
        if len(stock_data) < 20:
            return 0.5
        
        try:
            # 相对于自身均线的位置
            ma20 = stock_data['收盘'].rolling(20).mean().iloc[-1]
            current_price = stock_data['收盘'].iloc[-1]
            
            relative_position = current_price / ma20 - 1
            
            relative_strength_score = min(max(relative_position / 0.2, 0), 1)  # 相对于MA20的位置
            
            return max(0, min(1, relative_strength_score))
        except Exception as e:
            self.logger.debug(f"计算相对强度得分失败: {e}")
            return 0.5

    def multi_strategy_selection(self, scored_stocks, max_select):
        """多策略选择，确保覆盖不同类型"""
        if not scored_stocks:
            return []
        
        # 按总分排序
        scored_stocks.sort(key=lambda x: x['total_score'], reverse=True)
        
        # 策略1: 选择总分最高的50%
        top_by_total = scored_stocks[:max_select//2]
        
        # 策略2: 选择动量得分最高的（捕捉爆发型）
        momentum_sorted = sorted(scored_stocks, key=lambda x: x['breakdown']['momentum'], reverse=True)
        top_by_momentum = momentum_sorted[:max_select//4]
        
        # 策略3: 选择资金得分最高的（捕捉资金推动型）
        capital_sorted = sorted(scored_stocks, key=lambda x: x['breakdown']['capital'], reverse=True)
        top_by_capital = capital_sorted[:max_select//4]
        
        # 策略4: 选择趋势得分最高的（捕捉趋势型）
        trend_sorted = sorted(scored_stocks, key=lambda x: x['breakdown']['trend'], reverse=True)
        top_by_trend = trend_sorted[:max_select//4]
        
        # 合并并去重
        all_selected = top_by_total + top_by_momentum + top_by_capital + top_by_trend
        unique_selected = {}
        for stock in all_selected:
            if stock['code'] not in unique_selected:
                unique_selected[stock['code']] = stock
        
        # 取前max_select只
        final_selected = list(unique_selected.values())[:max_select]
        
        self.logger.info(f"多策略选择: 总分前{len(top_by_total)} + 动量前{len(top_by_momentum)} + 资金前{len(top_by_capital)} + 趋势前{len(top_by_trend)} = 去重后{len(final_selected)}只")
        
        return [stock['code'] for stock in final_selected]

    def analyze_stocks_in_detail(self, data_fetcher, stock_codes, industry_strength, 
                               dragon_analyzer, market_data, industry_data):
        """详细分析股票 - 修复版本"""
        results = []
        
        for i, stock_code in enumerate(stock_codes):
            self.logger.debug(f"详细分析第 {i+1}/{len(stock_codes)} 只股票: {stock_code}")
            
            try:
                stock_data = data_fetcher.get_stock_data(
                    stock_code, 
                    start_date=(datetime.now() - timedelta(days=60)).strftime("%Y%m%d")
                )
                if stock_data is None or len(stock_data) < 20:
                    continue
                
                # 检查必要的列是否存在
                necessary_columns = ['收盘', '开盘', '最高', '最低', '成交量']
                missing_columns = [col for col in necessary_columns if col not in stock_data.columns]
                
                if missing_columns:
                    continue
                
                # 计算技术指标
                try:
                    stock_data['MA5'] = stock_data['收盘'].rolling(5).mean()
                    stock_data['MA10'] = stock_data['收盘'].rolling(10).mean()
                    stock_data['MA20'] = stock_data['收盘'].rolling(20).mean()
                    stock_data['成交量_MA5'] = stock_data['成交量'].rolling(5).mean()
                except Exception as e:
                    continue
                
                # 使用增强版龙头识别分析
                dragon_analysis = dragon_analyzer.enhanced_identify_dragon(stock_data, industry_data, market_data)
                if dragon_analysis is None:
                    continue
                
                latest = stock_data.iloc[-1]
                prev = stock_data.iloc[-2] if len(stock_data) >= 2 else latest
            
                # 判断龙头特征 - 使用兼容函数
                is_space_dragon = check_space_dragon(stock_data)
                is_intraday_dragon = check_intraday_dragon(latest, prev)
                is_steady_dragon = check_steady_dragon(stock_data)
                is_trend_dragon = check_trend_dragon(stock_data)  # 添加趋势龙检查
                
                # 计算综合得分
                score = calculate_score(
                    stock_data, is_space_dragon, is_intraday_dragon, 
                    is_steady_dragon, industry_strength, dragon_analysis['composite_score']
                )
                
                if score > 25:  # 基础阈值
                    stock_name = data_fetcher.get_stock_name(stock_code)
                    dragon_type = get_dragon_type(is_space_dragon, is_intraday_dragon, is_steady_dragon, is_trend_dragon)
                    
                    self.logger.info(f"发现候选龙头股: {stock_code} {stock_name} ({dragon_type}), 得分: {score:.1f}")
                    
                    results.append({
                        '代码': stock_code,
                        '名称': stock_name,
                        '类型': dragon_type,
                        '最新价': latest['收盘'],
                        '涨跌幅': (latest['收盘'] - prev['收盘']) / prev['收盘'] * 100 if len(stock_data) >= 2 else 0,
                        '成交量比': latest['成交量'] / latest['成交量_MA5'] if latest['成交量_MA5'] > 0 else 0,
                        '得分': score,
                        '龙头分析': dragon_analysis
                    })
                        
            except Exception as e:
                self.logger.error(f"分析股票 {stock_code} 时发生错误: {e}")
                continue
        
        return results

    def quick_scan_stocks(self, data_fetcher, stock_codes, industry_strength):
        """快速扫描剩余股票，防止漏网之鱼"""
        results = []
        quick_threshold = self.config.get('analysis.quick_scan_threshold', 35)  # 快速扫描阈值
        
        self.logger.info(f"快速扫描 {len(stock_codes)} 只剩余股票...")
        
        for i, stock_code in enumerate(stock_codes):
            # 每扫描50只打印一次进度
            if i % 50 == 0 and i > 0:
                self.logger.info(f"快速扫描进度: {i}/{len(stock_codes)}")
            
            try:
                # 获取较少的数据进行快速分析
                stock_data = data_fetcher.get_stock_data(
                    stock_code, 
                    start_date=(datetime.now() - timedelta(days=30)).strftime("%Y%m%d")
                )
                if stock_data is None or len(stock_data) < 10:
                    continue
                
                # 快速计算技术指标
                stock_data['MA5'] = stock_data['收盘'].rolling(5).mean()
                stock_data['成交量_MA5'] = stock_data['成交量'].rolling(5).mean()
                
                latest = stock_data.iloc[-1]
                prev = stock_data.iloc[-2] if len(stock_data) >= 2 else latest
                
                # 快速判断龙头特征
                is_space_dragon = check_space_dragon(stock_data)
                is_intraday_dragon = check_intraday_dragon(latest, prev)
                is_steady_dragon = check_steady_dragon(stock_data)
                
                # 快速计算得分（简化版）
                quick_score = self.calculate_quick_score(
                    stock_data, is_space_dragon, is_intraday_dragon, is_steady_dragon, industry_strength
                )
                
                # 如果快速得分很高，说明可能是漏网之鱼，进行详细分析
                if quick_score > quick_threshold:
                    self.logger.info(f"发现潜在漏网之鱼: {stock_code}, 快速得分: {quick_score:.1f}")
                    
                    # 进行详细分析
                    stock_name = data_fetcher.get_stock_name(stock_code)
                    dragon_type = get_dragon_type(is_space_dragon, is_intraday_dragon, is_steady_dragon)
                    
                    results.append({
                        '代码': stock_code,
                        '名称': stock_name,
                        '类型': dragon_type,
                        '最新价': latest['收盘'],
                        '涨跌幅': (latest['收盘'] - prev['收盘']) / prev['收盘'] * 100 if len(stock_data) >= 2 else 0,
                        '成交量比': latest['成交量'] / latest['成交量_MA5'] if latest['成交量_MA5'] > 0 else 0,
                        '得分': quick_score,  # 使用快速得分
                        '龙头分析': {'composite_score': quick_score/100, 'dragon_type': dragon_type}
                    })
                        
            except Exception:
                continue
        
        self.logger.info(f"快速扫描完成，发现 {len(results)} 只潜在漏网之鱼")
        return results

    def calculate_quick_score(self, stock_data, is_space, is_intraday, is_steady, industry_strength):
        """快速计算得分（简化版）"""
        latest = stock_data.iloc[-1]
        score = 0
        
        if is_space:
            score += 25  # 降低空间龙权重
        if is_intraday:
            score += 20  # 降低日内龙权重
        if is_steady:
            score += 15  # 降低中军龙权重
        
        # 量比得分
        volume_ratio = latest['成交量'] / latest['成交量_MA5'] if latest['成交量_MA5'] > 0 else 1
        if volume_ratio > 2:
            score += 12
        elif volume_ratio > 1.5:
            score += 8
        
        # 均线得分
        ma5 = latest['MA5'] if not pd.isna(latest['MA5']) else 0
        if ma5 > 0 and latest['收盘'] > ma5:
            score += 10
        
        # 行业强度
        score += industry_strength * 0.3
        
        return score

    def identify_hot_industries(self, industry_df):
        """识别热点板块"""
        if industry_df is None or industry_df.empty:
            self.logger.error("行业数据为空")
            return None
            
        # 确保所需的列存在
        required_columns = ['涨跌幅', '换手率', '上涨家数']
        available_columns = [col for col in required_columns if col in industry_df.columns]
        
        if len(available_columns) < 2:
            self.logger.error(f"行业数据缺少必要列，仅有: {list(industry_df.columns)}")
            return None
        
        try:
            # 计算板块强度指标
            weights = self.config.get('analysis.industry_strength_weights', {})
            
            # 动态调整权重基于可用列
            industry_df['强度'] = 0
            total_weight = 0
            
            for col in available_columns:
                weight = weights.get(col, 0.3)
                # 标准化列数据
                if col == '涨跌幅':
                    normalized_col = industry_df[col] / 10  # 假设涨跌幅在-10%到10%之间
                elif col == '换手率':
                    normalized_col = industry_df[col] / 20  # 假设换手率在0-20%之间
                else:
                    normalized_col = industry_df[col] / 100  # 假设上涨家数比例
                
                industry_df['强度'] += normalized_col * weight
                total_weight += weight
            
            if total_weight > 0:
                industry_df['强度'] = industry_df['强度'] / total_weight
            
            # 按强度排序
            hot_industries_count = self.config.get('analysis.hot_industries_count', 5)
            hot_industries = industry_df.sort_values('强度', ascending=False).head(hot_industries_count)
            
            industry_names = [row['板块名称'] for _, row in hot_industries.iterrows() if '板块名称' in row]
            self.logger.info(f"识别到热点板块: {industry_names}")
            return hot_industries
            
        except Exception as e:
            self.logger.error(f"识别热点板块失败: {e}")
            return None

    def generate_daily_report(self, hot_industries, industry_dragon_heads, db_manager, 
                             market_sentiment, market_cycle, strategy_advice):
        """生成每日报告"""
        report = ""
        report += "=" * 60 + "\n"
        report += "          专业龙头股每日分析报告\n"
        report += f"          日期: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        report += "=" * 60 + "\n\n"
        
        # 市场环境分析
        report += "【市场环境分析】\n"
        report += f"市场情绪: {market_sentiment}\n"
        report += f"市场周期: {market_cycle}\n"
        report += f"策略建议: {strategy_advice}\n\n"
        
        # 热点板块分析
        report += "【热点板块分析】\n"
        for i, (_, row) in enumerate(hot_industries.iterrows(), 1):
            report += f"{i}. {row['板块名称']} - 涨幅: {row['涨跌幅']}% - 强度: {row['强度']:.2f}\n"
        report += "\n"
        
        # 龙头股推荐
        report += "【龙头股推荐】\n"
        
        all_dragon_heads = []
        for industry_name, dragon_heads in industry_dragon_heads.items():
            if len(dragon_heads) > 0:
                report += f"\n--- {industry_name} ---\n"
                for i, (_, row) in enumerate(dragon_heads.iterrows(), 1):
                    report += f"{i}. {row['代码']} {row['名称']} ({row['类型']}) - 得分: {row['得分']:.1f}\n"
                    report += f"   最新价: {row['最新价']:.2f} | 涨跌幅: {row['涨跌幅']:.2f}% | 量比: {row['成交量比']:.2f}\n"
                    
                    # 显示龙头分析结果
                    analysis = row.get('龙头分析', {})
                    if analysis:
                        report += f"   龙头评分: {analysis.get('composite_score', 0):.2f} "
                        report += f"(行业排名: {analysis.get('industry_rank', 0):.2f}, "
                        report += f"资金流向: {analysis.get('capital_flow', 0):.2f})\n"
                
                all_dragon_heads.append(row)
        
        if len(all_dragon_heads) == 0:
            report += "今日未发现符合条件的龙头股\n"
            self.logger.warning("今日未发现符合条件的龙头股")
        
        # 按得分排序
        if len(all_dragon_heads) > 0:
            all_dragon_heads_df = pd.DataFrame(all_dragon_heads)
            top_dragons = all_dragon_heads_df.sort_values('得分', ascending=False).head(5)
            
            report += "\n【综合推荐】\n"
            for i, (_, row) in enumerate(top_dragons.iterrows(), 1):
                report += f"{i}. {row['代码']} {row['名称']} ({row['类型']}) - 得分: {row['得分']:.1f}\n"
            
            # 保存推荐股票到数据库
            current_date = datetime.now().strftime("%Y-%m-%d")
            db_manager.add_recommended_stocks(current_date, top_dragons)
        
        report += "\n"
        
        # 投资建议
        report += "【操作建议】\n"
        report += "1. 优先选择得分高的龙头股\n"
        report += "2. 空间龙适合激进型投资者，中军龙适合稳健型投资者\n"
        report += "3. 建议结合次日开盘情况决定具体操作策略\n"
        report += "4. 严格执行止损纪律，控制单笔交易风险\n"
        
        return report
        
    def generate_investment_advice(self, industry_dragon_heads, risk_manager, market_sentiment):
        """生成具体的投资建议 - 修复版本"""
        advice = "\n【具体投资建议】\n"
        
        # 计算总推荐仓位
        total_recommended_position = 0
        portfolio_value = 100000  # 假设10万元本金
        
        for industry_name, dragon_heads in industry_dragon_heads.items():
            if len(dragon_heads) > 0:
                top_stock = dragon_heads.iloc[0]  # 取每个行业得分最高的股票
                
                # 修复：使用正确的参数调用仓位计算方法
                try:
                    # 获取必要的参数
                    dragon_score = top_stock['得分'] / 100  # 转换为0-1范围
                    dragon_type = top_stock.get('类型', 'unknown')
                    current_drawdown = 0.0  # 假设当前无回撤
                    volatility = 0.05  # 默认波动率
                    
                    # 调用仓位计算方法
                    position_result = risk_manager.calculate_position_size(
                        dragon_score=dragon_score,
                        dragon_type=dragon_type,
                        current_drawdown=current_drawdown,
                        portfolio_value=portfolio_value,
                        market_sentiment=market_sentiment,
                        volatility=volatility
                    )
                    
                    position_value = position_result.get('position_value', 0)
                    position_percent = (position_value / portfolio_value) * 100
                    
                    advice += f"{industry_name}龙头({top_stock['代码']})：建议仓位{position_percent:.1f}%\n"
                    total_recommended_position += position_percent
                    
                except Exception as e:
                    self.logger.warning(f"仓位计算失败 {top_stock['代码']}: {e}")
                    # 使用简化方法作为备选
                    position_percent = self.calculate_simple_position_size(
                        top_stock['得分'], portfolio_value, market_sentiment
                    )
                    advice += f"{industry_name}龙头({top_stock['代码']})：建议仓位{position_percent:.1f}%\n"
                    total_recommended_position += position_percent
        
        # 根据市场情绪调整总仓位
        sentiment_multiplier = risk_manager.get_sentiment_multiplier(market_sentiment)
        
        total_recommended_position *= sentiment_multiplier
        total_recommended_position = min(total_recommended_position, 100)  # 不超过100%
        
        advice += f"\n总建议仓位: {total_recommended_position:.1f}%\n"
        advice += "操作策略: 分批建仓，首次买入不超过建议仓位的50%\n"
        advice += "止损策略: 单只股票最大亏损不超过本金的2%\n"
        advice += "持有周期: 短线3-5天，中军龙可适当延长\n"
        
        return advice
        
    def calculate_simple_position_size(self, dragon_score, portfolio_value, market_sentiment):
        """简化的仓位计算方法 - 避免复杂的参数依赖"""
        try:
            # 基础仓位比例
            base_ratio = 0.1  # 10%基础仓位
            
            # 根据得分调整
            score_multiplier = dragon_score / 100  # 得分转换为0-1的比例
            
            # 根据市场情绪调整
            sentiment_multipliers = {
                'bullish': 1.2,
                'optimistic': 1.0,
                'neutral': 0.8,
                'pessimistic': 0.5,
                'bearish': 0.3
            }
            sentiment_multiplier = sentiment_multipliers.get(market_sentiment.lower(), 0.8)
            
            # 计算最终仓位
            final_ratio = base_ratio * score_multiplier * sentiment_multiplier
            final_ratio = max(0.02, min(final_ratio, 0.2))  # 限制在2%-20%之间
            
            return portfolio_value * final_ratio
            
        except Exception as e:
            self.logger.error(f"简化仓位计算失败: {e}")
            return portfolio_value * 0.05  # 默认5%仓位
        
  
    def run_analysis(self):
        """运行增强版选股分析"""
        # 初始化配置
        config = ConfigManager.get_instance()
        
        # 设置日志
        logger = self.setup_logging()
        
        logger.info("="*50)
        logger.info("开始增强版龙头股分析...")
        start_time = time.time()
        
        try:
            # 初始化数据库管理器
            db_manager = StockDatabase(config)
            
            # 初始化数据获取器
            data_fetcher = EnhancedDataFetcher(config)
            
            # 初始化分析器
            technical_analyzer = AdvancedTechnicalAnalyzer(config)
            fundamental_analyzer = FundamentalAnalyzer(config)
            dragon_analyzer = AdvancedDragonAnalyzer(config)
            market_analyzer = MarketCycleAnalyzer(config)
            risk_manager = AdvancedRiskManagementSystem(config)
            report_visualizer = ReportVisualizer(config, db_manager)
            
            # 获取市场数据
            logger.info("获取市场数据...")
            market_data = data_fetcher.get_market_data()
            
            # 分析市场周期和情绪
            market_sentiment = "中性"
            market_cycle = "震荡"
            strategy_advice = "谨慎操作"
            
            if market_data is not None and not market_data.empty:
                try:
                    market_sentiment = market_analyzer.analyze_market_sentiment(market_data)
                    market_cycle = market_analyzer.determine_market_cycle(market_data)
                    strategy_advice = market_analyzer.get_recommended_strategy(market_cycle, market_sentiment)
                except Exception as e:
                    logger.warning(f"市场分析失败: {e}")
            
            logger.info(f"市场情绪: {market_sentiment}, 市场周期: {market_cycle}")
            logger.info(f"策略建议: {strategy_advice}")
            
            # 步骤1: 识别最强热点板块
            logger.info("步骤1: 识别最强热点板块...")
            industry_df = data_fetcher.get_industry_data()
            if industry_df is None or industry_df.empty:
                logger.error("获取热点板块失败，程序退出")
                return
            
            hot_industries = self.identify_hot_industries(industry_df)
            if hot_industries is None or hot_industries.empty:
                logger.error("识别热点板块失败，程序退出")
                return
            
            # 步骤2: 筛选龙头候选
            logger.info("步骤2: 筛选龙头候选股...")
            industry_dragon_heads = {}
            
            for _, row in hot_industries.iterrows():
                industry_name = row['板块名称']
                industry_strength = row['强度']
                
                logger.info(f"处理板块: {industry_name}, 强度: {industry_strength:.2f}")
                
                # 获取板块成分股
                industry_stocks = data_fetcher.get_industry_stocks(industry_name)
                if not industry_stocks:
                    logger.warning(f"无法获取板块'{industry_name}'的成分股，跳过")
                    continue
                
                # 使用新的智能筛选方法
                dragon_heads = self.intelligent_dragon_screening(
                    data_fetcher, industry_stocks, industry_strength, 
                    dragon_analyzer, market_data, industry_df
                )
                industry_dragon_heads[industry_name] = dragon_heads
                
                logger.info(f"  找到 {len(dragon_heads)} 只候选龙头股")
            
            # 准备分析结果数据，用于可视化
            analysis_results = {
                'hot_industries': hot_industries,
                'industry_dragon_heads': industry_dragon_heads,
                'market_sentiment': market_sentiment,
                'market_cycle': market_cycle,
                'strategy_advice': strategy_advice
            }
            
            # 步骤3: 生成报告
            logger.info("步骤3: 生成分析报告...")
            report = self.generate_daily_report(
                hot_industries, industry_dragon_heads, db_manager,
                market_sentiment, market_cycle, strategy_advice
            )
            
            # 步骤4: 生成投资建议
            logger.info("步骤4: 生成投资建议...")
            investment_advice = self.generate_investment_advice(
                industry_dragon_heads, risk_manager, market_sentiment
            )
            report += "\n" + investment_advice
            
            # 步骤5: 可视化分析
            logger.info("步骤5: 生成可视化报告...")
            
            # 获取追踪数据进行可视化
            tracking_data = db_manager.get_tracking_data(config.get('analysis.tracking_days', 30))
            
            if tracking_data is not None and not tracking_data.empty:
                try:
                    report_visualizer.create_performance_dashboard(tracking_data)
                except Exception as e:
                    logger.error(f"创建绩效仪表板失败: {e}")
            else:
                logger.warning("没有足够的追踪数据生成绩效仪表板")
            
            # 创建交互式仪表板
            try:
                dashboard_path = os.path.join(config.get('report.output_directory', 'reports'), 
                                            f"dragon_analysis_dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html")
                report_visualizer.create_interactive_dashboard(analysis_results, dashboard_path)
            except Exception as e:
                logger.error(f"创建交互式仪表板失败: {e}")
            
            # 创建综合报告
            try:
                comprehensive_report_path = os.path.join(config.get('report.output_directory', 'reports'), 
                                                       f"comprehensive_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html")
                report_visualizer.create_comprehensive_report(analysis_results, comprehensive_report_path)
            except Exception as e:
                logger.error(f"创建综合报告失败: {e}")
            
            # 保存文本报告到文件
            output_dir = config.get('report.output_directory', 'reports')
            os.makedirs(output_dir, exist_ok=True)
            txt_filename = f"{output_dir}/龙头股分析报告_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            
            with open(txt_filename, "w", encoding="utf-8") as f:
                f.write(report)
            
            end_time = time.time()
            elapsed_time = end_time - start_time
            
            logger.info(f"分析完成! 耗时: {elapsed_time:.2f}秒")
            logger.info(f"文本报告已保存到: {txt_filename}")
            
            # 在控制台打印报告
            print(report)
            
        except Exception as e:
            logger.error(f"选股过程中发生未预期的错误: {e}")
            import traceback
            traceback.print_exc()
        
        logger.info("龙头股分析任务完成!")
        logger.info("="*50)

def run_enhanced_stock_analysis():
    """运行增强版选股分析"""
    config = ConfigManager.get_instance()
    selector = AdvancedDragonSelector(config)
    selector.run_analysis()

if __name__ == "__main__":
    run_enhanced_stock_analysis()