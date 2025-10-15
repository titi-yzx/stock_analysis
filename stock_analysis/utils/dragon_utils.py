import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Tuple
import akshare as ak

logger = logging.getLogger(__name__)

class DragonStockUtils:
    """龙头股识别工具类 - 核心算法实现"""
    
    def __init__(self, config=None):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # 缓存股票名称
        self.stock_name_cache = {}
        
        # 龙头识别参数
        self.dragon_params = {
            'space_dragon': {
                'min_limit_up_days': 2,
                'max_limit_up_days': 10,
                'volume_ratio_threshold': 1.5,
                'momentum_threshold': 0.1
            },
            'intraday_dragon': {
                'intraday_strength_threshold': 0.095,
                'volume_ratio_threshold': 2.0,
                'time_efficiency_threshold': 0.9
            },
            'steady_dragon': {
                'volatility_threshold': 0.03,
                'trend_stability_threshold': 0.7,
                'market_cap_preference': 'large'
            },
            'trend_dragon': {
                'trend_strength_threshold': 0.6,
                'momentum_persistence_threshold': 0.8,
                'volume_confirmation_threshold': 1.2
            }
        }
    
    def check_space_dragon(self, stock_data: pd.DataFrame) -> Dict[str, Any]:
        """
        检查空间龙特征 - 连板龙头
        返回详细分析结果而不仅仅是布尔值
        """
        try:
            if stock_data is None or len(stock_data) < 10:
                return {'is_dragon': False, 'reason': '数据不足', 'confidence': 0}
            
            analysis_result = {
                'is_dragon': False,
                'type': 'space_dragon',
                'confidence': 0,
                'factors': {},
                'reason': ''
            }
            
            # 1. 连板天数检查
            limit_up_days = 0
            limit_up_details = []
            
            for i in range(1, min(11, len(stock_data))):
                if self.is_limit_up(stock_data.iloc[-i]):
                    limit_up_days += 1
                    limit_up_details.append({
                        'date': stock_data.index[-i] if hasattr(stock_data.index, '__len__') else f"day_{-i}",
                        'is_limit_up': True
                    })
                else:
                    limit_up_details.append({
                        'date': stock_data.index[-i] if hasattr(stock_data.index, '__len__') else f"day_{-i}",
                        'is_limit_up': False
                    })
                    break
            
            analysis_result['factors']['limit_up_days'] = limit_up_days
            analysis_result['factors']['limit_up_details'] = limit_up_details
            
            # 2. 量比检查
            volume_ratio = self._calculate_volume_ratio(stock_data)
            analysis_result['factors']['volume_ratio'] = volume_ratio
            
            # 3. 动量检查
            momentum = self._calculate_momentum(stock_data)
            analysis_result['factors']['momentum'] = momentum
            
            # 4. 板块效应检查
            sector_effect = self._assess_sector_effect(stock_data)
            analysis_result['factors']['sector_effect'] = sector_effect
            
            # 5. 封单强度检查
            order_strength = self._assess_order_strength(stock_data)
            analysis_result['factors']['order_strength'] = order_strength
            
            # 综合判断
            score_components = []
            
            # 连板天数得分
            if limit_up_days >= self.dragon_params['space_dragon']['min_limit_up_days']:
                limit_up_score = min(limit_up_days / self.dragon_params['space_dragon']['max_limit_up_days'], 1.0)
                score_components.append(limit_up_score * 0.4)
            else:
                score_components.append(0)
            
            # 量比得分
            volume_score = min(volume_ratio / 3.0, 1.0) if volume_ratio > 1 else volume_ratio
            score_components.append(volume_score * 0.25)
            
            # 动量得分
            momentum_score = min(momentum / 0.2, 1.0)
            score_components.append(momentum_score * 0.2)
            
            # 板块效应得分
            score_components.append(sector_effect * 0.15)
            
            confidence = sum(score_components)
            analysis_result['confidence'] = confidence
            
            # 判断是否为空间龙
            if (limit_up_days >= self.dragon_params['space_dragon']['min_limit_up_days'] and 
                volume_ratio >= self.dragon_params['space_dragon']['volume_ratio_threshold'] and
                confidence > 0.6):
                analysis_result['is_dragon'] = True
                analysis_result['reason'] = f"连续{limit_up_days}天涨停，量比{volume_ratio:.2f}，动量{momentum:.2%}"
            else:
                analysis_result['reason'] = f"连板天数不足或量比不够: {limit_up_days}天，量比{volume_ratio:.2f}"
            
            return analysis_result
            
        except Exception as e:
            self.logger.error(f"空间龙检查失败: {e}")
            return {'is_dragon': False, 'reason': f'检查失败: {str(e)}', 'confidence': 0}
    
    def check_intraday_dragon(self, latest_data: pd.Series, prev_data: pd.Series) -> Dict[str, Any]:
        """
        检查日内龙特征 - 快速涨停龙头
        返回详细分析结果
        """
        try:
            analysis_result = {
                'is_dragon': False,
                'type': 'intraday_dragon',
                'confidence': 0,
                'factors': {},
                'reason': ''
            }
            
            if latest_data is None or prev_data is None:
                return analysis_result
            
            # 1. 涨停速度检查
            open_price = latest_data['开盘']
            close_price = latest_data['收盘']
            high_price = latest_data['最高']
            low_price = latest_data['最低']
            
            # 计算日内强度
            intraday_strength = (close_price - open_price) / open_price
            analysis_result['factors']['intraday_strength'] = intraday_strength
            
            # 2. 涨停质量检查
            is_strong_limit_up = (close_price >= high_price * 0.995)  # 收盘价接近最高价
            has_small_lower_shadow = (close_price - low_price) / close_price < 0.03  # 下影线很小
            analysis_result['factors']['is_strong_limit_up'] = is_strong_limit_up
            analysis_result['factors']['has_small_lower_shadow'] = has_small_lower_shadow
            
            # 3. 量比检查
            volume_ratio = latest_data.get('成交量比', 1)
            if '成交量' in latest_data and '成交量' in prev_data:
                current_volume = latest_data['成交量']
                prev_volume_avg = prev_data.get('成交量_MA5', prev_data['成交量'])
                volume_ratio = current_volume / prev_volume_avg if prev_volume_avg > 0 else 1
            
            analysis_result['factors']['volume_ratio'] = volume_ratio
            
            # 4. 时间效率检查（简化版）
            # 假设数据是日线，无法精确到分钟，使用价格区间估算
            price_range_ratio = (high_price - low_price) / close_price
            time_efficiency = 1 - price_range_ratio  # 价格区间越小，时间效率越高
            analysis_result['factors']['time_efficiency'] = time_efficiency
            
            # 综合判断
            score_components = []
            
            # 日内强度得分
            if intraday_strength >= self.dragon_params['intraday_dragon']['intraday_strength_threshold']:
                strength_score = min(intraday_strength / 0.2, 1.0)
                score_components.append(strength_score * 0.4)
            else:
                score_components.append(0)
            
            # 涨停质量得分
            quality_score = 0
            if is_strong_limit_up:
                quality_score += 0.5
            if has_small_lower_shadow:
                quality_score += 0.5
            score_components.append(quality_score * 0.3)
            
            # 量比得分
            volume_score = min(volume_ratio / 3.0, 1.0)
            score_components.append(volume_score * 0.2)
            
            # 时间效率得分
            time_score = min(time_efficiency / 0.95, 1.0)
            score_components.append(time_score * 0.1)
            
            confidence = sum(score_components)
            analysis_result['confidence'] = confidence
            
            # 判断是否为日内龙
            if (intraday_strength >= self.dragon_params['intraday_dragon']['intraday_strength_threshold'] and
                volume_ratio >= self.dragon_params['intraday_dragon']['volume_ratio_threshold'] and
                confidence > 0.6):
                analysis_result['is_dragon'] = True
                analysis_result['reason'] = f"日内强度{intraday_strength:.2%}，量比{volume_ratio:.2f}"
            else:
                analysis_result['reason'] = f"日内强度或量比不足: {intraday_strength:.2%}，量比{volume_ratio:.2f}"
            
            return analysis_result
            
        except Exception as e:
            self.logger.error(f"日内龙检查失败: {e}")
            return {'is_dragon': False, 'reason': f'检查失败: {str(e)}', 'confidence': 0}
    
    def check_steady_dragon(self, stock_data: pd.DataFrame) -> Dict[str, Any]:
        """
        检查中军龙特征 - 趋势稳定龙头
        返回详细分析结果
        """
        try:
            if stock_data is None or len(stock_data) < 20:
                return {'is_dragon': False, 'reason': '数据不足', 'confidence': 0}
            
            analysis_result = {
                'is_dragon': False,
                'type': 'steady_dragon',
                'confidence': 0,
                'factors': {},
                'reason': ''
            }
            
            # 1. 波动率检查
            volatility = self._calculate_volatility(stock_data)
            analysis_result['factors']['volatility'] = volatility
            
            # 2. 趋势稳定性检查
            trend_stability = self._calculate_trend_stability(stock_data)
            analysis_result['factors']['trend_stability'] = trend_stability
            
            # 3. 均线排列检查
            ma_arrangement = self._check_ma_arrangement(stock_data)
            analysis_result['factors']['ma_arrangement'] = ma_arrangement
            
            # 4. 成交量稳定性检查
            volume_stability = self._calculate_volume_stability(stock_data)
            analysis_result['factors']['volume_stability'] = volume_stability
            
            # 5. 相对强度检查
            relative_strength = self._calculate_relative_strength(stock_data)
            analysis_result['factors']['relative_strength'] = relative_strength
            
            # 综合判断
            score_components = []
            
            # 波动率得分（低波动得分高）
            if volatility <= self.dragon_params['steady_dragon']['volatility_threshold']:
                vol_score = 1 - (volatility / self.dragon_params['steady_dragon']['volatility_threshold'])
                score_components.append(vol_score * 0.3)
            else:
                score_components.append(0)
            
            # 趋势稳定性得分
            if trend_stability >= self.dragon_params['steady_dragon']['trend_stability_threshold']:
                trend_score = min(trend_stability / 0.9, 1.0)
                score_components.append(trend_score * 0.3)
            else:
                score_components.append(0)
            
            # 均线排列得分
            score_components.append(ma_arrangement * 0.2)
            
            # 成交量稳定性得分
            score_components.append(volume_stability * 0.1)
            
            # 相对强度得分
            score_components.append(relative_strength * 0.1)
            
            confidence = sum(score_components)
            analysis_result['confidence'] = confidence
            
            # 判断是否为中军龙
            if (volatility <= self.dragon_params['steady_dragon']['volatility_threshold'] and
                trend_stability >= self.dragon_params['steady_dragon']['trend_stability_threshold'] and
                confidence > 0.6):
                analysis_result['is_dragon'] = True
                analysis_result['reason'] = f"波动率{volatility:.2%}，趋势稳定性{trend_stability:.2f}"
            else:
                analysis_result['reason'] = f"波动率或趋势稳定性不足: {volatility:.2%}，{trend_stability:.2f}"
            
            return analysis_result
            
        except Exception as e:
            self.logger.error(f"中军龙检查失败: {e}")
            return {'is_dragon': False, 'reason': f'检查失败: {str(e)}', 'confidence': 0}
    
    def check_trend_dragon(self, stock_data: pd.DataFrame) -> Dict[str, Any]:
        """
        检查趋势龙特征 - 趋势强劲龙头
        返回详细分析结果
        """
        try:
            if stock_data is None or len(stock_data) < 30:
                return {'is_dragon': False, 'reason': '数据不足', 'confidence': 0}
            
            analysis_result = {
                'is_dragon': False,
                'type': 'trend_dragon',
                'confidence': 0,
                'factors': {},
                'reason': ''
            }
            
            # 1. 趋势强度检查
            trend_strength = self._calculate_trend_strength(stock_data)
            analysis_result['factors']['trend_strength'] = trend_strength
            
            # 2. 动量持续性检查
            momentum_persistence = self._calculate_momentum_persistence(stock_data)
            analysis_result['factors']['momentum_persistence'] = momentum_persistence
            
            # 3. 量价配合检查
            volume_price_confirmation = self._check_volume_price_confirmation(stock_data)
            analysis_result['factors']['volume_price_confirmation'] = volume_price_confirmation
            
            # 4. 突破有效性检查
            breakout_effectiveness = self._check_breakout_effectiveness(stock_data)
            analysis_result['factors']['breakout_effectiveness'] = breakout_effectiveness
            
            # 5. 技术指标确认
            technical_confirmation = self._check_technical_confirmation(stock_data)
            analysis_result['factors']['technical_confirmation'] = technical_confirmation
            
            # 综合判断
            score_components = []
            
            # 趋势强度得分
            if trend_strength >= self.dragon_params['trend_dragon']['trend_strength_threshold']:
                trend_score = min(trend_strength / 0.9, 1.0)
                score_components.append(trend_score * 0.3)
            else:
                score_components.append(0)
            
            # 动量持续性得分
            if momentum_persistence >= self.dragon_params['trend_dragon']['momentum_persistence_threshold']:
                momentum_score = min(momentum_persistence / 0.95, 1.0)
                score_components.append(momentum_score * 0.3)
            else:
                score_components.append(0)
            
            # 量价配合得分
            score_components.append(volume_price_confirmation * 0.2)
            
            # 突破有效性得分
            score_components.append(breakout_effectiveness * 0.1)
            
            # 技术指标确认得分
            score_components.append(technical_confirmation * 0.1)
            
            confidence = sum(score_components)
            analysis_result['confidence'] = confidence
            
            # 判断是否为趋势龙
            if (trend_strength >= self.dragon_params['trend_dragon']['trend_strength_threshold'] and
                momentum_persistence >= self.dragon_params['trend_dragon']['momentum_persistence_threshold'] and
                confidence > 0.6):
                analysis_result['is_dragon'] = True
                analysis_result['reason'] = f"趋势强度{trend_strength:.2f}，动量持续性{momentum_persistence:.2f}"
            else:
                analysis_result['reason'] = f"趋势强度或动量持续性不足: {trend_strength:.2f}，{momentum_persistence:.2f}"
            
            return analysis_result
            
        except Exception as e:
            self.logger.error(f"趋势龙检查失败: {e}")
            return {'is_dragon': False, 'reason': f'检查失败: {str(e)}', 'confidence': 0}
    
    def is_limit_up(self, data_point: pd.Series) -> bool:
        """
        精确判断是否涨停 - 考虑A股不同板块规则
        """
        try:
            # 获取股票代码
            stock_code = None
            for code_field in ['代码', 'symbol', '股票代码']:
                if code_field in data_point:
                    stock_code = str(data_point[code_field])
                    break
            
            if stock_code is None:
                # 如果无法获取代码，使用默认规则
                stock_code = "000001"
            
            # 获取价格数据
            open_price = data_point.get('开盘', 0)
            close_price = data_point.get('收盘', 0)
            high_price = data_point.get('最高', 0)
            low_price = data_point.get('最低', 0)
            
            if open_price <= 0 or close_price <= 0:
                return False
            
            # 确定涨停阈值
            limit_up_threshold = self._get_limit_up_threshold(stock_code)
            
            # 判断涨停
            price_change = (close_price - open_price) / open_price
            is_limit_up = price_change >= limit_up_threshold - 0.001  # 考虑浮点误差
            
            # 额外检查：收盘价等于最高价（典型涨停特征）
            if is_limit_up:
                is_limit_up = abs(close_price - high_price) / close_price < 0.001
            
            return is_limit_up
            
        except Exception as e:
            self.logger.warning(f"涨停判断失败: {e}")
            return False
    
    def calculate_comprehensive_score(self, stock_data: pd.DataFrame, 
                                    dragon_analyses: List[Dict[str, Any]], 
                                    industry_strength: float, 
                                    dragon_analysis_score: float = 0.5) -> Dict[str, Any]:
        """
        计算综合得分 - 多维度评估
        """
        try:
            if stock_data is None or len(stock_data) < 10:
                return {'total_score': 0, 'breakdown': {}}
            
            score_breakdown = {}
            total_score = 0
            
            # 1. 龙头特征得分 (40%)
            dragon_feature_score = self._calculate_dragon_feature_score(dragon_analyses)
            score_breakdown['dragon_feature'] = dragon_feature_score
            total_score += dragon_feature_score * 0.4
            
            # 2. 量价配合得分 (20%)
            volume_price_score = self._calculate_volume_price_score(stock_data)
            score_breakdown['volume_price'] = volume_price_score
            total_score += volume_price_score * 0.2
            
            # 3. 技术面得分 (15%)
            technical_score = self._calculate_technical_score(stock_data)
            score_breakdown['technical'] = technical_score
            total_score += technical_score * 0.15
            
            # 4. 行业强度得分 (10%)
            industry_score = min(industry_strength * 2, 1.0)  # 标准化行业强度
            score_breakdown['industry'] = industry_score
            total_score += industry_score * 0.1
            
            # 5. 龙头分析得分 (15%)
            dragon_analysis_normalized = min(dragon_analysis_score * 2, 1.0)
            score_breakdown['dragon_analysis'] = dragon_analysis_normalized
            total_score += dragon_analysis_normalized * 0.15
            
            # 确保总分在合理范围内
            total_score = max(0, min(100, total_score * 100))
            
            result = {
                'total_score': total_score,
                'breakdown': score_breakdown,
                'weighted_components': {
                    'dragon_feature': dragon_feature_score * 0.4,
                    'volume_price': volume_price_score * 0.2,
                    'technical': technical_score * 0.15,
                    'industry': industry_score * 0.1,
                    'dragon_analysis': dragon_analysis_normalized * 0.15
                }
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"综合得分计算失败: {e}")
            return {'total_score': 0, 'breakdown': {}}
    
    def get_dragon_type(self, space_dragon: bool, intraday_dragon: bool, 
                       steady_dragon: bool, trend_dragon: bool) -> str:
        """
        获取龙头类型 - 基于多个特征判断
        """
        try:
            dragon_scores = {
                'space_dragon': 1 if space_dragon else 0,
                'intraday_dragon': 1 if intraday_dragon else 0,
                'steady_dragon': 1 if steady_dragon else 0,
                'trend_dragon': 1 if trend_dragon else 0
            }
            
            # 如果有多个特征，选择得分最高的
            max_score = max(dragon_scores.values())
            if max_score == 0:
                return "潜力股"
            
            # 获取所有最高得分的类型
            max_types = [dragon_type for dragon_type, score in dragon_scores.items() if score == max_score]
            
            # 优先级：空间龙 > 趋势龙 > 日内龙 > 中军龙
            priority_order = ['space_dragon', 'trend_dragon', 'intraday_dragon', 'steady_dragon']
            
            for dragon_type in priority_order:
                if dragon_type in max_types:
                    return self._format_dragon_type(dragon_type)
            
            return "混合龙头"
            
        except Exception as e:
            self.logger.warning(f"龙头类型判断失败: {e}")
            return "其他"
    
    def get_stock_name(self, stock_code: str, data_fetcher=None) -> str:
        """
        获取股票名称 - 带缓存和多数据源
        """
        try:
            # 验证股票代码
            valid_code = self._validate_stock_code(stock_code)
            if valid_code is None:
                return stock_code
            
            # 检查缓存
            if valid_code in self.stock_name_cache:
                return self.stock_name_cache[valid_code]
            
            # 如果提供了data_fetcher，使用它获取股票名称
            if data_fetcher and hasattr(data_fetcher, 'get_stock_name'):
                stock_name = data_fetcher.get_stock_name(valid_code)
                if stock_name and stock_name != valid_code:
                    self.stock_name_cache[valid_code] = stock_name
                    return stock_name
            
            # 使用akshare获取股票名称
            stock_name = self._get_stock_name_akshare(valid_code)
            if stock_name and stock_name != valid_code:
                self.stock_name_cache[valid_code] = stock_name
                return stock_name
            
            # 如果获取失败，返回代码
            self.stock_name_cache[valid_code] = valid_code
            return valid_code
            
        except Exception as e:
            self.logger.warning(f"获取股票名称失败 {stock_code}: {e}")
            return stock_code
    
    # ==================== 辅助计算方法 ====================
    
    def _calculate_volume_ratio(self, stock_data: pd.DataFrame) -> float:
        """计算量比"""
        try:
            if '成交量' not in stock_data.columns:
                return 1.0
            
            current_volume = stock_data['成交量'].iloc[-1]
            
            # 计算5日均量
            if len(stock_data) >= 5:
                volume_ma5 = stock_data['成交量'].rolling(5).mean().iloc[-1]
            else:
                volume_ma5 = stock_data['成交量'].mean()
            
            volume_ratio = current_volume / volume_ma5 if volume_ma5 > 0 else 1.0
            return volume_ratio
            
        except Exception as e:
            self.logger.debug(f"量比计算失败: {e}")
            return 1.0
    
    def _calculate_momentum(self, stock_data: pd.DataFrame) -> float:
        """计算动量"""
        try:
            if len(stock_data) < 5:
                return 0
            
            current_price = stock_data['收盘'].iloc[-1]
            price_5_days_ago = stock_data['收盘'].iloc[-5]
            
            momentum = (current_price - price_5_days_ago) / price_5_days_ago
            return momentum
            
        except Exception as e:
            self.logger.debug(f"动量计算失败: {e}")
            return 0
    
    def _assess_sector_effect(self, stock_data: pd.DataFrame) -> float:
        """评估板块效应"""
        # 简化实现，实际应该分析同板块其他股票表现
        return 0.5
    
    def _assess_order_strength(self, stock_data: pd.DataFrame) -> float:
        """评估封单强度"""
        # 简化实现，实际应该分析涨停封单量
        return 0.5
    
    def _calculate_volatility(self, stock_data: pd.DataFrame) -> float:
        """计算波动率"""
        try:
            if len(stock_data) < 10:
                return 0.05
            
            returns = stock_data['收盘'].pct_change().dropna()
            volatility = returns.std()
            return volatility
            
        except Exception as e:
            self.logger.debug(f"波动率计算失败: {e}")
            return 0.05
    
    def _calculate_trend_stability(self, stock_data: pd.DataFrame) -> float:
        """计算趋势稳定性"""
        try:
            if len(stock_data) < 20:
                return 0.5
            
            close_prices = stock_data['收盘']
            ma20 = close_prices.rolling(20).mean()
            
            # 计算价格在MA20上方的比例
            above_ma20 = (close_prices > ma20).iloc[-10:].mean()
            
            # 计算趋势斜率稳定性
            if len(stock_data) >= 30:
                recent_prices = close_prices.iloc[-30:]
                x = np.arange(len(recent_prices))
                slope = np.polyfit(x, recent_prices, 1)[0]
                slope_stability = 1 - min(abs(slope) / np.mean(recent_prices) * 100, 1)
            else:
                slope_stability = 0.5
            
            trend_stability = (above_ma20 + slope_stability) / 2
            return trend_stability
            
        except Exception as e:
            self.logger.debug(f"趋势稳定性计算失败: {e}")
            return 0.5
    
    def _check_ma_arrangement(self, stock_data: pd.DataFrame) -> float:
        """检查均线排列"""
        try:
            if len(stock_data) < 60:
                return 0.5
            
            close_prices = stock_data['收盘']
            ma5 = close_prices.rolling(5).mean().iloc[-1]
            ma10 = close_prices.rolling(10).mean().iloc[-1]
            ma20 = close_prices.rolling(20).mean().iloc[-1]
            ma60 = close_prices.rolling(60).mean().iloc[-1]
            
            # 多头排列得分
            if ma5 > ma10 > ma20 > ma60:
                return 1.0
            elif ma5 > ma10 and ma10 > ma20:
                return 0.7
            elif ma5 > ma20:
                return 0.5
            else:
                return 0.3
                
        except Exception as e:
            self.logger.debug(f"均线排列检查失败: {e}")
            return 0.5
    
    def _calculate_volume_stability(self, stock_data: pd.DataFrame) -> float:
        """计算成交量稳定性"""
        try:
            if len(stock_data) < 20:
                return 0.5
            
            volume = stock_data['成交量']
            volume_ma20 = volume.rolling(20).mean()
            volume_std = volume.rolling(20).std()
            
            # 计算变异系数（标准差/均值）
            cv = volume_std / volume_ma20
            volume_stability = 1 - min(cv.iloc[-1], 1)  # 变异系数越小，稳定性越高
            
            return volume_stability
            
        except Exception as e:
            self.logger.debug(f"成交量稳定性计算失败: {e}")
            return 0.5
    
    def _calculate_relative_strength(self, stock_data: pd.DataFrame) -> float:
        """计算相对强度"""
        try:
            if len(stock_data) < 20:
                return 0.5
            
            close_prices = stock_data['收盘']
            ma20 = close_prices.rolling(20).mean().iloc[-1]
            current_price = close_prices.iloc[-1]
            
            relative_strength = (current_price - ma20) / ma20
            normalized_strength = min(max(relative_strength / 0.2 + 0.5, 0), 1)
            
            return normalized_strength
            
        except Exception as e:
            self.logger.debug(f"相对强度计算失败: {e}")
            return 0.5
    
    def _calculate_trend_strength(self, stock_data: pd.DataFrame) -> float:
        """计算趋势强度"""
        try:
            if len(stock_data) < 30:
                return 0.5
            
            close_prices = stock_data['收盘']
            
            # 计算多个时间框架的趋势
            short_trend = self._calculate_single_trend(close_prices, 5)
            medium_trend = self._calculate_single_trend(close_prices, 10)
            long_trend = self._calculate_single_trend(close_prices, 20)
            
            # 综合趋势强度
            trend_strength = (short_trend + medium_trend + long_trend) / 3
            return trend_strength
            
        except Exception as e:
            self.logger.debug(f"趋势强度计算失败: {e}")
            return 0.5
    
    def _calculate_single_trend(self, prices: pd.Series, period: int) -> float:
        """计算单一周期趋势"""
        try:
            if len(prices) < period:
                return 0.5
            
            recent_prices = prices.iloc[-period:]
            x = np.arange(len(recent_prices))
            slope = np.polyfit(x, recent_prices, 1)[0]
            
            # 标准化斜率
            normalized_slope = min(max(slope / np.mean(recent_prices) * period * 10, 0), 1)
            return normalized_slope
            
        except Exception as e:
            self.logger.debug(f"单一趋势计算失败: {e}")
            return 0.5
    
    def _calculate_momentum_persistence(self, stock_data: pd.DataFrame) -> float:
        """计算动量持续性"""
        try:
            if len(stock_data) < 10:
                return 0.5
            
            close_prices = stock_data['收盘']
            
            # 计算连续上涨天数
            positive_days = 0
            for i in range(1, min(6, len(close_prices))):
                if close_prices.iloc[-i] > close_prices.iloc[-i-1]:
                    positive_days += 1
                else:
                    break
            
            momentum_persistence = positive_days / 5
            return momentum_persistence
            
        except Exception as e:
            self.logger.debug(f"动量持续性计算失败: {e}")
            return 0.5
    
    def _check_volume_price_confirmation(self, stock_data: pd.DataFrame) -> float:
        """检查量价配合"""
        try:
            if len(stock_data) < 10:
                return 0.5
            
            close_prices = stock_data['收盘']
            volume = stock_data['成交量']
            
            # 计算价格和成交量的相关性
            price_changes = close_prices.pct_change().dropna()
            volume_changes = volume.pct_change().dropna()
            
            if len(price_changes) > 5 and len(volume_changes) > 5:
                valid_data = pd.concat([price_changes, volume_changes], axis=1).dropna()
                if len(valid_data) > 5:
                    correlation = valid_data.iloc[:, 0].corr(valid_data.iloc[:, 1])
                    # 量价正相关得分高
                    volume_price_score = (correlation + 1) / 2
                    return volume_price_score
            
            return 0.5
            
        except Exception as e:
            self.logger.debug(f"量价配合检查失败: {e}")
            return 0.5
    
    def _check_breakout_effectiveness(self, stock_data: pd.DataFrame) -> float:
        """检查突破有效性"""
        try:
            if len(stock_data) < 20:
                return 0.5
            
            close_prices = stock_data['收盘']
            recent_high = close_prices.iloc[-20:-1].max()
            current_price = close_prices.iloc[-1]
            
            # 突破有效性
            if current_price > recent_high:
                # 计算突破幅度
                breakout_ratio = (current_price - recent_high) / recent_high
                effectiveness = min(breakout_ratio / 0.05, 1.0)  # 突破5%为完全有效
                return effectiveness
            else:
                return 0.0
                
        except Exception as e:
            self.logger.debug(f"突破有效性检查失败: {e}")
            return 0.5
    
    def _check_technical_confirmation(self, stock_data: pd.DataFrame) -> float:
        """检查技术指标确认"""
        try:
            if len(stock_data) < 20:
                return 0.5
            
            close_prices = stock_data['收盘']
            
            # RSI确认
            rsi = self._calculate_rsi(close_prices)
            rsi_value = rsi.iloc[-1] if len(rsi) > 0 else 50
            rsi_confirmation = 1 if rsi_value > 50 else 0.5
            
            # MACD确认
            macd, signal, _ = self._calculate_macd(close_prices)
            macd_value = macd.iloc[-1] if len(macd) > 0 else 0
            signal_value = signal.iloc[-1] if len(signal) > 0 else 0
            macd_confirmation = 1 if macd_value > signal_value else 0.5
            
            technical_confirmation = (rsi_confirmation + macd_confirmation) / 2
            return technical_confirmation
            
        except Exception as e:
            self.logger.debug(f"技术指标确认检查失败: {e}")
            return 0.5
    
    def _calculate_dragon_feature_score(self, dragon_analyses: List[Dict[str, Any]]) -> float:
        """计算龙头特征得分"""
        try:
            if not dragon_analyses:
                return 0
            
            # 取最高置信度
            max_confidence = max([analysis.get('confidence', 0) for analysis in dragon_analyses])
            return max_confidence
            
        except Exception as e:
            self.logger.debug(f"龙头特征得分计算失败: {e}")
            return 0
    
    def _calculate_volume_price_score(self, stock_data: pd.DataFrame) -> float:
        """计算量价配合得分"""
        try:
            volume_ratio = self._calculate_volume_ratio(stock_data)
            volume_price_confirmation = self._check_volume_price_confirmation(stock_data)
            
            volume_price_score = (min(volume_ratio / 2, 1.0) * 0.6 + volume_price_confirmation * 0.4)
            return volume_price_score
            
        except Exception as e:
            self.logger.debug(f"量价配合得分计算失败: {e}")
            return 0.5
    
    def _calculate_technical_score(self, stock_data: pd.DataFrame) -> float:
        """计算技术面得分"""
        try:
            trend_strength = self._calculate_trend_strength(stock_data)
            ma_arrangement = self._check_ma_arrangement(stock_data)
            technical_confirmation = self._check_technical_confirmation(stock_data)
            
            technical_score = (trend_strength * 0.4 + ma_arrangement * 0.3 + technical_confirmation * 0.3)
            return technical_score
            
        except Exception as e:
            self.logger.debug(f"技术面得分计算失败: {e}")
            return 0.5
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """计算RSI"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_macd(self, prices: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """计算MACD"""
        exp1 = prices.ewm(span=12).mean()
        exp2 = prices.ewm(span=26).mean()
        macd = exp1 - exp2
        signal = macd.ewm(span=9).mean()
        histogram = macd - signal
        return macd, signal, histogram
    
    def _get_limit_up_threshold(self, stock_code: str) -> float:
        """获取涨停阈值"""
        # 主板、科创板、创业板、北交所的涨停规则
        if stock_code.startswith('68') or stock_code.startswith('30'):
            return 0.20  # 科创板和创业板20%
        elif stock_code.startswith('8') or stock_code.startswith('4'):
            return 0.30  # 北交所30%
        else:
            return 0.10  # 主板10%
    
    def _validate_stock_code(self, stock_code: str) -> Optional[str]:
        """验证股票代码"""
        try:
            code = str(stock_code).strip()
            
            # 移除前缀
            if code.startswith(('sh', 'sz', 'SH', 'SZ')):
                code = code[2:]
            
            # 验证格式
            if len(code) != 6 or not code.isdigit():
                return None
            
            return code
            
        except Exception as e:
            self.logger.debug(f"股票代码验证失败 {stock_code}: {e}")
            return None
    
    def _get_stock_name_akshare(self, stock_code: str) -> str:
        """使用akshare获取股票名称"""
        try:
            stock_info = ak.stock_individual_info_em(symbol=stock_code)
            if stock_info is not None and not stock_info.empty:
                # 查找名称列
                for col in ['value', 'item', '名称', '股票名称']:
                    if col in stock_info.columns:
                        name = stock_info[col].iloc[0]
                        if isinstance(name, str) and name.strip() and name != '--':
                            return name.strip()
            
            return stock_code
            
        except Exception as e:
            self.logger.debug(f"akshare获取股票名称失败 {stock_code}: {e}")
            return stock_code
    
    def _format_dragon_type(self, dragon_type: str) -> str:
        """格式化龙头类型"""
        type_mapping = {
            'space_dragon': '空间龙',
            'intraday_dragon': '日内龙',
            'steady_dragon': '中军龙',
            'trend_dragon': '趋势龙'
        }
        return type_mapping.get(dragon_type, dragon_type)

# ==================== 兼容原有函数 ====================

def check_space_dragon(data):
    """兼容原有函数 - 空间龙检查"""
    utils = DragonStockUtils()
    result = utils.check_space_dragon(data)
    return result['is_dragon']

def check_intraday_dragon(latest, prev):
    """兼容原有函数 - 日内龙检查"""
    utils = DragonStockUtils()
    result = utils.check_intraday_dragon(latest, prev)
    return result['is_dragon']

def check_steady_dragon(data):
    """兼容原有函数 - 中军龙检查"""
    utils = DragonStockUtils()
    result = utils.check_steady_dragon(data)
    return result['is_dragon']

def check_trend_dragon(data):
    """兼容原有函数 - 趋势龙检查"""
    utils = DragonStockUtils()
    result = utils.check_trend_dragon(data)
    return result['is_dragon']

def is_limit_up(data_point):
    """兼容原有函数 - 涨停判断"""
    utils = DragonStockUtils()
    return utils.is_limit_up(data_point)

def calculate_score(data, is_space, is_intraday, is_steady, industry_strength, dragon_score=0.5):
    """兼容原有函数 - 综合得分计算"""
    utils = DragonStockUtils()
    
    # 构建龙头分析结果
    dragon_analyses = []
    if is_space:
        dragon_analyses.append({'type': 'space_dragon', 'confidence': 0.8})
    if is_intraday:
        dragon_analyses.append({'type': 'intraday_dragon', 'confidence': 0.8})
    if is_steady:
        dragon_analyses.append({'type': 'steady_dragon', 'confidence': 0.8})
    
    result = utils.calculate_comprehensive_score(data, dragon_analyses, industry_strength, dragon_score)
    return result['total_score']

def get_dragon_type(is_space, is_intraday, is_steady, is_trend=False):
    """兼容原有函数 - 龙头类型判断"""
    utils = DragonStockUtils()
    return utils.get_dragon_type(is_space, is_intraday, is_steady, is_trend)

def get_stock_name(stock_code, data_fetcher=None):
    """兼容原有函数 - 获取股票名称"""
    utils = DragonStockUtils()
    return utils.get_stock_name(stock_code, data_fetcher)