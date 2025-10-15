import logging
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta

from stock_analysis.data.data_fetcher import EnhancedDataFetcher
from stock_analysis.config.config_manager import ConfigManager

class FundamentalAnalyzer:
    """增强版基本面分析器 - 专门针对A股特性优化"""
    
    def __init__(self, config: ConfigManager):
        self.config = config
        self.data_fetcher = EnhancedDataFetcher(config)
        self.logger = logging.getLogger(__name__)
        
        # 基本面评分权重配置
        self.weights = {
            'valuation': 0.25,      # 估值指标
            'profitability': 0.30,  # 盈利能力
            'growth': 0.25,         # 成长性
            'safety': 0.20          # 财务安全性
        }

    def get_comprehensive_fundamental_data(self, stock_code: str) -> Optional[Dict[str, Any]]:
        """获取全面的基本面数据"""
        try:
            fundamental_data = {}
            
            # 1. 财务指标数据
            financial_data = self._get_financial_indicators(stock_code)
            if financial_data:
                fundamental_data.update(financial_data)
            
            # 2. 估值数据
            valuation_data = self._get_valuation_data(stock_code)
            if valuation_data:
                fundamental_data.update(valuation_data)
            
            # 3. 成长性数据
            growth_data = self._get_growth_data(stock_code)
            if growth_data:
                fundamental_data.update(growth_data)
            
            # 4. 财务安全数据
            safety_data = self._get_financial_safety(stock_code)
            if safety_data:
                fundamental_data.update(safety_data)
            
            # 5. 计算综合基本面评分
            if fundamental_data:
                fundamental_data['composite_score'] = self._calculate_fundamental_score(fundamental_data)
                fundamental_data['fundamental_grade'] = self._get_fundamental_grade(fundamental_data['composite_score'])
            
            return fundamental_data if fundamental_data else None
            
        except Exception as e:
            self.logger.error(f"获取股票{stock_code}基本面数据失败: {e}")
            return None

    def _get_financial_indicators(self, stock_code: str) -> Optional[Dict[str, Any]]:
        """获取财务指标数据"""
        try:
            # 使用akshare获取财务分析指标
            financial_df = self.data_fetcher.get_financial_data(stock_code)
            
            if financial_df is None or financial_df.empty:
                return None
            
            # 获取最新一期数据
            latest_data = financial_df.iloc[0] if len(financial_df) > 0 else financial_df
            
            return {
                'profitability': {
                    'roe': self._safe_get(latest_data, '净资产收益率', 'ROE'),
                    'roa': self._safe_get(latest_data, '总资产报酬率', '总资产收益率'),
                    'gross_margin': self._safe_get(latest_data, '销售毛利率', '毛利率'),
                    'net_margin': self._safe_get(latest_data, '销售净利率', '净利率'),
                    'expense_ratio': self._safe_get(latest_data, '期间费用率', '三费比例')
                },
                'efficiency': {
                    'asset_turnover': self._safe_get(latest_data, '总资产周转率', '资产周转率'),
                    'inventory_turnover': self._safe_get(latest_data, '存货周转率'),
                    'receivable_turnover': self._safe_get(latest_data, '应收账款周转率')
                }
            }
        except Exception as e:
            self.logger.debug(f"获取财务指标失败 {stock_code}: {e}")
            return None

    def _get_valuation_data(self, stock_code: str) -> Optional[Dict[str, Any]]:
        """获取估值数据"""
        try:
            # 获取实时估值数据
            valuation_data = self.data_fetcher.get_valuation_data(stock_code)
            
            if valuation_data is None:
                return None
            
            return {
                'valuation': {
                    'pe_ttm': valuation_data.get('pe_ttm'),
                    'pb': valuation_data.get('pb'),
                    'ps_ttm': valuation_data.get('ps_ttm'),
                    'dividend_yield': valuation_data.get('dividend_yield'),
                    'market_cap': valuation_data.get('total_mv')  # 总市值
                }
            }
        except Exception as e:
            self.logger.debug(f"获取估值数据失败 {stock_code}: {e}")
            return None

    def _get_growth_data(self, stock_code: str) -> Optional[Dict[str, Any]]:
        """获取成长性数据"""
        try:
            # 获取历史财务数据计算成长性
            growth_df = self.data_fetcher.get_historical_financials(stock_code, periods=4)
            
            if growth_df is None or len(growth_df) < 2:
                return None
            
            # 计算各项增长率
            revenue_growth = self._calculate_growth_rate(growth_df, 'revenue')
            profit_growth = self._calculate_growth_rate(growth_df, 'net_profit')
            eps_growth = self._calculate_growth_rate(growth_df, 'eps')
            
            return {
                'growth': {
                    'revenue_growth_yoy': revenue_growth.get('yoy'),
                    'revenue_growth_qoq': revenue_growth.get('qoq'),
                    'profit_growth_yoy': profit_growth.get('yoy'),
                    'profit_growth_qoq': profit_growth.get('qoq'),
                    'eps_growth_yoy': eps_growth.get('yoy'),
                    'eps_growth_qoq': eps_growth.get('qoq')
                }
            }
        except Exception as e:
            self.logger.debug(f"获取成长性数据失败 {stock_code}: {e}")
            return None

    def _get_financial_safety(self, stock_code: str) -> Optional[Dict[str, Any]]:
        """获取财务安全数据"""
        try:
            safety_df = self.data_fetcher.get_balance_sheet_data(stock_code)
            
            if safety_df is None or safety_df.empty:
                return None
            
            latest_data = safety_df.iloc[0]
            
            # 计算财务安全指标
            debt_ratio = self._safe_get(latest_data, '资产负债率', 'debt_ratio')
            current_ratio = self._safe_get(latest_data, '流动比率', 'current_ratio')
            quick_ratio = self._safe_get(latest_data, '速动比率', 'quick_ratio')
            
            return {
                'safety': {
                    'debt_ratio': debt_ratio,
                    'current_ratio': current_ratio,
                    'quick_ratio': quick_ratio,
                    'cash_ratio': self._safe_get(latest_data, '现金比率'),
                    'interest_coverage': self._safe_get(latest_data, '利息保障倍数')
                }
            }
        except Exception as e:
            self.logger.debug(f"获取财务安全数据失败 {stock_code}: {e}")
            return None

    def _calculate_fundamental_score(self, fundamental_data: Dict[str, Any]) -> float:
        """计算基本面综合评分"""
        score = 0
        max_score = 100
        
        try:
            # 1. 估值评分 (25%)
            valuation_score = self._calculate_valuation_score(fundamental_data.get('valuation', {}))
            score += valuation_score * self.weights['valuation']
            
            # 2. 盈利能力评分 (30%)
            profitability_score = self._calculate_profitability_score(fundamental_data.get('profitability', {}))
            score += profitability_score * self.weights['profitability']
            
            # 3. 成长性评分 (25%)
            growth_score = self._calculate_growth_score(fundamental_data.get('growth', {}))
            score += growth_score * self.weights['growth']
            
            # 4. 财务安全评分 (20%)
            safety_score = self._calculate_safety_score(fundamental_data.get('safety', {}))
            score += safety_score * self.weights['safety']
            
            return min(score * 100, max_score)  # 转换为百分制
            
        except Exception as e:
            self.logger.error(f"计算基本面评分失败: {e}")
            return 50  # 默认中等分数

    def _calculate_valuation_score(self, valuation_data: Dict[str, Any]) -> float:
        """计算估值评分"""
        score = 0.5  # 基础分
        
        try:
            pe = valuation_data.get('pe_ttm')
            pb = valuation_data.get('pb')
            ps = valuation_data.get('ps_ttm')
            
            # PE评分 (A股特性：不同行业PE差异大，这里采用相对评估)
            if pe and pe > 0:
                if pe < 15:
                    score += 0.3
                elif pe < 30:
                    score += 0.2
                elif pe < 50:
                    score += 0.1
                else:
                    score += 0.0
            
            # PB评分
            if pb and pb > 0:
                if pb < 1.5:
                    score += 0.2
                elif pb < 3:
                    score += 0.1
                else:
                    score += 0.0
            
            return min(score, 1.0)
        except Exception:
            return 0.5

    def _calculate_profitability_score(self, profitability_data: Dict[str, Any]) -> float:
        """计算盈利能力评分"""
        score = 0
        
        try:
            roe = profitability_data.get('roe')
            net_margin = profitability_data.get('net_margin')
            
            # ROE评分 (A股优秀公司ROE通常>15%)
            if roe:
                if roe > 20:
                    score += 0.5
                elif roe > 15:
                    score += 0.4
                elif roe > 10:
                    score += 0.3
                elif roe > 5:
                    score += 0.2
                else:
                    score += 0.1
            
            # 净利率评分
            if net_margin:
                if net_margin > 20:
                    score += 0.3
                elif net_margin > 15:
                    score += 0.25
                elif net_margin > 10:
                    score += 0.2
                elif net_margin > 5:
                    score += 0.15
                else:
                    score += 0.1
            
            # 毛利率评分
            gross_margin = profitability_data.get('gross_margin')
            if gross_margin:
                if gross_margin > 40:
                    score += 0.2
                elif gross_margin > 30:
                    score += 0.15
                elif gross_margin > 20:
                    score += 0.1
                else:
                    score += 0.05
            
            return min(score, 1.0)
        except Exception:
            return 0.5

    def _calculate_growth_score(self, growth_data: Dict[str, Any]) -> float:
        """计算成长性评分"""
        score = 0.3  # 基础分
        
        try:
            revenue_growth = growth_data.get('revenue_growth_yoy')
            profit_growth = growth_data.get('profit_growth_yoy')
            
            # 营收增长评分
            if revenue_growth:
                if revenue_growth > 30:
                    score += 0.4
                elif revenue_growth > 20:
                    score += 0.3
                elif revenue_growth > 10:
                    score += 0.2
                elif revenue_growth > 0:
                    score += 0.1
            
            # 利润增长评分
            if profit_growth:
                if profit_growth > 30:
                    score += 0.3
                elif profit_growth > 20:
                    score += 0.25
                elif profit_growth > 10:
                    score += 0.2
                elif profit_growth > 0:
                    score += 0.15
            
            return min(score, 1.0)
        except Exception:
            return 0.5

    def _calculate_safety_score(self, safety_data: Dict[str, Any]) -> float:
        """计算财务安全评分"""
        score = 0.5  # 基础分
        
        try:
            debt_ratio = safety_data.get('debt_ratio')
            current_ratio = safety_data.get('current_ratio')
            
            # 负债率评分 (A股特性：不同行业负债率标准不同)
            if debt_ratio:
                if debt_ratio < 40:
                    score += 0.3
                elif debt_ratio < 60:
                    score += 0.2
                elif debt_ratio < 80:
                    score += 0.1
                else:
                    score += 0.0
            
            # 流动比率评分
            if current_ratio:
                if current_ratio > 2:
                    score += 0.2
                elif current_ratio > 1.5:
                    score += 0.15
                elif current_ratio > 1:
                    score += 0.1
                else:
                    score += 0.0
            
            return min(score, 1.0)
        except Exception:
            return 0.5

    def _get_fundamental_grade(self, score: float) -> str:
        """根据评分获取基本面等级"""
        if score >= 80:
            return "优秀"
        elif score >= 70:
            return "良好"
        elif score >= 60:
            return "一般"
        elif score >= 50:
            return "关注"
        else:
            return "谨慎"

    def _safe_get(self, data, *keys):
        """安全获取数据"""
        for key in keys:
            if hasattr(data, 'get') and key in data:
                value = data.get(key)
                if value is not None and not pd.isna(value):
                    return float(value)
        return None

    def _calculate_growth_rate(self, df, metric):
        """计算增长率"""
        try:
            if len(df) < 2:
                return {'yoy': None, 'qoq': None}
            
            # 同比计算
            if len(df) >= 4:
                current = df.iloc[0][metric] if metric in df.columns else None
                previous_year = df.iloc[3][metric] if metric in df.columns else None
                yoy_growth = ((current / previous_year) - 1) * 100 if current and previous_year and previous_year != 0 else None
            else:
                yoy_growth = None
            
            # 环比计算
            current = df.iloc[0][metric] if metric in df.columns else None
            previous_quarter = df.iloc[1][metric] if metric in df.columns else None
            qoq_growth = ((current / previous_quarter) - 1) * 100 if current and previous_quarter and previous_quarter != 0 else None
            
            return {'yoy': yoy_growth, 'qoq': qoq_growth}
        except Exception:
            return {'yoy': None, 'qoq': None}

    def analyze_industry_fundamentals(self, industry_stocks: List[str]) -> Dict[str, Any]:
        """分析行业基本面"""
        try:
            industry_scores = []
            valid_stocks = 0
            
            for stock_code in industry_stocks:
                fundamental_data = self.get_comprehensive_fundamental_data(stock_code)
                if fundamental_data and 'composite_score' in fundamental_data:
                    industry_scores.append(fundamental_data['composite_score'])
                    valid_stocks += 1
            
            if not industry_scores:
                return {
                    'industry_score': 50,
                    'valid_stocks': 0,
                    'score_distribution': '未知'
                }
            
            avg_score = np.mean(industry_scores)
            std_score = np.std(industry_scores)
            
            return {
                'industry_score': avg_score,
                'valid_stocks': valid_stocks,
                'score_distribution': f"{avg_score:.1f}±{std_score:.1f}",
                'max_score': max(industry_scores),
                'min_score': min(industry_scores)
            }
            
        except Exception as e:
            self.logger.error(f"分析行业基本面失败: {e}")
            return {'industry_score': 50, 'valid_stocks': 0, 'score_distribution': '分析失败'}