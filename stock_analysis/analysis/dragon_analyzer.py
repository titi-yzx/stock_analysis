import pandas as pd
import numpy as np
import akshare as ak
from datetime import datetime, timedelta
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

class AdvancedDragonAnalyzer:
    """增强版龙头识别分析器 - 专为A股市场优化"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
    def get_column_name(self, data, possible_names):
        """智能获取数据中存在的列名"""
        for name in possible_names:
            if name in data.columns:
                return name
        return None

    def enhanced_identify_dragon(self, stock_data, industry_data, market_data):
        """增强版龙头识别算法 - 多因子综合评估"""
        try:
            if stock_data is None or len(stock_data) < 20:
                self.logger.warning("股票数据不足，无法进行龙头识别")
                return None
            
            # 计算基础技术指标
            stock_data = self._calculate_basic_indicators(stock_data)
            
            factors = {}
            
            # 计算各个因子
            factors['strength'] = self.calculate_strength_factor(stock_data)
            factors['capital'] = self.calculate_capital_factor(stock_data)
            factors['timing'] = self.calculate_timing_factor(stock_data, industry_data, market_data)
            factors['position'] = self.calculate_position_factor(stock_data, industry_data)
            factors['quality'] = self.calculate_quality_factor(stock_data)
            factors['momentum'] = self.calculate_momentum_factor(stock_data)  # 新增动量因子
            
            # 使用加权评分计算综合龙头得分
            weights = self.config.get('dragon_analysis.factor_weights', {
                'strength': 0.25,    # 降低强度权重
                'capital': 0.25,     # 资金权重保持
                'timing': 0.15,      # 降低时机权重
                'position': 0.15,    # 地位权重保持
                'quality': 0.10,     # 质量权重保持
                'momentum': 0.10     # 新增动量权重
            })
            
            composite_score = sum(factors[key] * weights.get(key, 0) for key in factors)
            
            # 确保分数在合理范围内
            composite_score = max(0, min(1, composite_score))
            
            # 计算行业排名
            industry_rank = self.calculate_industry_rank(stock_data, industry_data)
            
            result = {
                'composite_score': composite_score,
                'factors': factors,
                'dragon_type': self.classify_dragon_type(factors),
                'industry_rank': industry_rank,
                'capital_flow': factors['capital'],
                'momentum_strength': factors['momentum'],
                'technical_health': factors['quality']
            }
            
            self.logger.debug(f"龙头识别完成: 综合得分 {composite_score:.3f}, 类型: {result['dragon_type']}")
            return result
            
        except Exception as e:
            self.logger.error(f"龙头识别过程中发生错误: {e}")
            return None
    
    def _calculate_basic_indicators(self, stock_data):
        """计算基础技术指标"""
        try:
            # 移动平均线
            stock_data['MA5'] = stock_data['收盘'].rolling(5).mean()
            stock_data['MA10'] = stock_data['收盘'].rolling(10).mean()
            stock_data['MA20'] = stock_data['收盘'].rolling(20).mean()
            stock_data['MA60'] = stock_data['收盘'].rolling(60).mean()
            
            # 成交量指标
            stock_data['VOLUME_MA5'] = stock_data['成交量'].rolling(5).mean()
            stock_data['VOLUME_MA20'] = stock_data['成交量'].rolling(20).mean()
            
            # 价格变化
            stock_data['PRICE_CHANGE'] = stock_data['收盘'].pct_change()
            stock_data['HIGH_LOW_RATIO'] = (stock_data['最高'] - stock_data['最低']) / stock_data['收盘']
            
            return stock_data
        except Exception as e:
            self.logger.warning(f"计算基础技术指标失败: {e}")
            return stock_data
    
    def calculate_strength_factor(self, stock_data):
        """计算强度因子 - 基于价格表现和连板情况"""
        if len(stock_data) < 10:
            return 0
        
        try:
            # 1. 近期涨幅（最近5日相对于10日前）
            if len(stock_data) >= 10:
                price_10 = stock_data['收盘'].iloc[-10]
            else:
                price_10 = stock_data['收盘'].iloc[0]
                
            recent_return = (stock_data['收盘'].iloc[-1] / price_10 - 1) * 100
            
            # 2. 连板天数
            limit_up_days = 0
            for i in range(1, min(6, len(stock_data))):
                if self.is_limit_up(stock_data.iloc[-i]):
                    limit_up_days += 1
                else:
                    break
            
            # 3. 价格相对强度（相对于自身均线的位置）
            ma20 = stock_data['MA20'].iloc[-1] if 'MA20' in stock_data.columns else stock_data['收盘'].rolling(20).mean().iloc[-1]
            price_vs_ma = (stock_data['收盘'].iloc[-1] / ma20 - 1) * 100 if ma20 > 0 else 0
            
            # 4. 突破强度（是否突破关键均线）
            breakthrough_strength = self._calculate_breakthrough_strength(stock_data)
            
            # 标准化并加权计算强度因子
            strength_score = (
                min(abs(recent_return), 30) / 30 * 0.3 * (1 if recent_return > 0 else 0.2) +  # 涨幅权重30%
                min(limit_up_days, 5) / 5 * 0.4 +          # 连板权重40%，封顶5连板
                min(max(price_vs_ma, 0), 20) / 20 * 0.2 +  # 相对强度权重20%，封顶20%，只考虑上涨
                breakthrough_strength * 0.1                # 突破强度权重10%
            )
            
            return max(0, min(1, strength_score))  # 确保在0-1范围内
            
        except Exception as e:
            self.logger.warning(f"计算强度因子失败: {e}")
            return 0.3
    
    def calculate_capital_factor(self, stock_data):
        """计算资金因子 - 基于成交量和资金流向"""
        if len(stock_data) < 10:
            return 0.5
        
        try:
            # 使用get_column_name获取列名
            close_col = self.get_column_name(stock_data, ['收盘', 'close', 'Close', 'CLOSE'])
            volume_col = self.get_column_name(stock_data, ['成交量', 'volume', 'Volume', 'VOLUME'])
            
            if not close_col or not volume_col:
                return 0.5
            
            # 1. 量比（当前成交量/5日均量）
            vol_ma5 = stock_data['VOLUME_MA5'].iloc[-1] if 'VOLUME_MA5' in stock_data.columns else stock_data[volume_col].rolling(5).mean().iloc[-1]
            volume_ratio = stock_data[volume_col].iloc[-1] / vol_ma5 if vol_ma5 > 0 else 1
            
            # 2. 资金流向估算（改进版）
            capital_flow_score = self._calculate_capital_flow(stock_data)
            
            # 3. 量价配合度（价格上涨时成交量放大为正向）
            price_up = 1 if stock_data['PRICE_CHANGE'].iloc[-1] > 0 else 0.5
            volume_up = 1 if volume_ratio > 1 else 0.5
            price_volume_match = 1 if (price_up == 1 and volume_up == 1) else 0.5
            
            # 4. 大单净流入估算
            big_order_score = self._estimate_big_order_flow(stock_data)
            
            # 标准化并加权计算资金因子
            capital_score = (
                min(volume_ratio, 3) / 3 * 0.3 +                  # 量比权重30%，封顶3倍
                capital_flow_score * 0.4 +                        # 资金流权重40%
                price_volume_match * 0.2 +                        # 量价配合权重20%
                big_order_score * 0.1                             # 大单净流入权重10%
            )
            
            return max(0, min(1, capital_score))  # 确保在0-1范围内
            
        except Exception as e:
            self.logger.warning(f"计算资金因子失败: {e}")
            return 0.4
    
    def calculate_timing_factor(self, stock_data, industry_data, market_data):
        """计算时机因子 - 基于板块启动时间和市场周期"""
        try:
            # 1. 板块强度（使用行业数据）
            industry_strength = 0.5  # 默认值
            if industry_data is not None and '强度' in industry_data.columns:
                industry_strength = industry_data['强度'].mean() if len(industry_data) > 0 else 0.5
                industry_strength = min(industry_strength, 1)  # 标准化
            
            # 2. 市场情绪（使用市场数据）
            market_sentiment = self._calculate_market_sentiment(market_data)
            
            # 3. 个股启动时机（相对于板块）
            timing_score = self._calculate_launch_timing(stock_data, industry_data)
            
            # 4. 技术面时机（金叉、突破等）
            technical_timing = self._calculate_technical_timing(stock_data)
            
            # 综合时机因子
            timing_factor = (
                industry_strength * 0.3 +        # 板块强度权重30%
                market_sentiment * 0.3 +         # 市场情绪权重30%
                timing_score * 0.2 +             # 启动时机权重20%
                technical_timing * 0.2           # 技术时机权重20%
            )
            
            return max(0, min(1, timing_factor))  # 确保在0-1范围内
            
        except Exception as e:
            self.logger.warning(f"计算时机因子失败: {e}")
            return 0.4
    
    def calculate_position_factor(self, stock_data, industry_data):
        """计算地位因子 - 基于板块内排名和市场影响力"""
        try:
            # 1. 涨幅计算
            stock_return = 0
            if len(stock_data) >= 5:
                stock_return = (stock_data['收盘'].iloc[-1] / stock_data['收盘'].iloc[-5] - 1) * 100
            
            # 2. 龙头效应（连板情况、涨停时间等）
            dragon_effect = self.calculate_dragon_effect(stock_data)
            
            # 3. 技术地位（价格位置）
            if len(stock_data) >= 20:
                ma20 = stock_data['MA20'].iloc[-1]
                price_position = stock_data['收盘'].iloc[-1] / ma20 if ma20 > 0 else 1
                position_bonus = min(max(price_position - 1, 0) * 2, 0.3)  # 相对于MA20的位置奖励
            else:
                position_bonus = 0
            
            # 4. 板块内相对强度
            industry_relative_strength = self._calculate_industry_relative_strength(stock_data, industry_data)
            
            # 标准化并加权计算地位因子
            position_score = (
                min(stock_return / 30 + 0.5, 1) * 0.4 +          # 涨幅权重40%，转换为0-1范围
                dragon_effect * 0.3 +                            # 龙头效应权重30%
                position_bonus * 0.15 +                          # 技术地位权重15%
                industry_relative_strength * 0.15                # 板块相对强度权重15%
            )
            
            return max(0, min(1, position_score))  # 确保在0-1范围内
            
        except Exception as e:
            self.logger.warning(f"计算地位因子失败: {e}")
            return 0.4
    
    def calculate_quality_factor(self, stock_data):
        """计算质量因子 - 基于基本面和技术面健康度"""
        if len(stock_data) < 20:
            return 0.5  # 数据不足时返回中性值
        
        try:
            # 1. 技术面健康度（波动性、趋势强度）
            returns = stock_data['收盘'].pct_change().dropna()
            if len(returns) > 0:
                volatility = returns.std() * np.sqrt(252)  # 年化波动率
            else:
                volatility = 0.3  # 默认值
            
            # 趋势强度
            trend_strength = self.calculate_trend_strength(stock_data)
            
            # 2. 量价健康度
            price_volume_health = self.calculate_price_volume_health(stock_data)
            
            # 3. 价格行为健康度
            price_action_health = self.calculate_price_action_health(stock_data)
            
            # 4. 基本面健康度（简化版）
            fundamental_health = self._estimate_fundamental_health(stock_data)
            
            # 标准化并加权计算质量因子
            quality_score = (
                (1 - min(volatility, 1)) * 0.25 +          # 波动率权重25%，越低越好
                trend_strength * 0.25 +                    # 趋势强度权重25%
                price_volume_health * 0.2 +                # 量价健康权重20%
                price_action_health * 0.2 +                # 价格行为健康权重20%
                fundamental_health * 0.1                   # 基本面健康权重10%
            )
            
            return max(0, min(1, quality_score))  # 确保在0-1范围内
            
        except Exception as e:
            self.logger.warning(f"计算质量因子失败: {e}")
            return 0.4
    
    def calculate_momentum_factor(self, stock_data):
        """计算动量因子 - 新增动量评估"""
        if len(stock_data) < 10:
            return 0.5
        
        try:
            # 1. 短期动量（5日）
            momentum_5d = (stock_data['收盘'].iloc[-1] / stock_data['收盘'].iloc[-5] - 1) * 100 if len(stock_data) >= 5 else 0
            
            # 2. 中期动量（20日）
            momentum_20d = (stock_data['收盘'].iloc[-1] / stock_data['收盘'].iloc[-20] - 1) * 100 if len(stock_data) >= 20 else 0
            
            # 3. 动量持续性
            momentum_persistence = self._calculate_momentum_persistence(stock_data)
            
            # 4. 动量加速度
            momentum_acceleration = self._calculate_momentum_acceleration(stock_data)
            
            # 综合动量因子
            momentum_score = (
                min(abs(momentum_5d), 20) / 20 * 0.3 * (1 if momentum_5d > 0 else 0.2) +
                min(abs(momentum_20d), 30) / 30 * 0.3 * (1 if momentum_20d > 0 else 0.2) +
                momentum_persistence * 0.2 +
                momentum_acceleration * 0.2
            )
            
            return max(0, min(1, momentum_score))
            
        except Exception as e:
            self.logger.warning(f"计算动量因子失败: {e}")
            return 0.4
    
    # 辅助计算方法
    def is_limit_up(self, data_point):
        """精确判断是否涨停 - 考虑A股不同板块规则"""
        try:
            # 处理不同的列名格式
            close_col = None
            open_col = None
            
            for col in ['收盘', 'close', 'Close', 'CLOSE']:
                if col in data_point:
                    close_col = col
                    break
                    
            for col in ['开盘', 'open', 'Open', 'OPEN']:
                if col in data_point:
                    open_col = col
                    break
            
            if not close_col or not open_col:
                return False
            
            # 获取股票代码
            code = None
            for col in ['代码', 'symbol', '股票代码']:
                if col in data_point:
                    code = data_point[col]
                    break
            
            if code is None:
                code = data_point.name if hasattr(data_point, 'name') else '000001'
            
            # 确定涨停阈值 - 精确匹配A股规则
            if isinstance(code, str):
                code_str = str(code)
                # 科创板 (68开头) 和创业板 (30开头) - 20%
                if code_str.startswith('68') or code_str.startswith('30'):
                    threshold = 1.20
                # 北交所 (8开头, 4开头) - 30%
                elif code_str.startswith('8') or code_str.startswith('4'):
                    threshold = 1.30
                # ST股 - 5%
                elif 'ST' in str(data_point.get('名称', '')) or code_str.startswith('ST'):
                    threshold = 1.05
                # 主板 - 10%
                else:
                    threshold = 1.10
            else:
                threshold = 1.10  # 默认主板阈值
                
            close_price = data_point[close_col]
            open_price = data_point[open_col]
            
            # 考虑价格精度，使用round避免浮点数误差
            return round(close_price, 2) >= round(open_price * threshold, 2)
            
        except Exception as e:
            self.logger.warning(f"判断涨停失败: {e}")
            return False
    
    def calculate_dragon_effect(self, stock_data):
        """计算龙头效应"""
        try:
            # 1. 连板天数
            limit_up_days = 0
            for i in range(1, min(6, len(stock_data))):
                if self.is_limit_up(stock_data.iloc[-i]):
                    limit_up_days += 1
                else:
                    break
            
            # 2. 涨停时间（使用涨幅作为代理）
            daily_change = 0
            if len(stock_data) >= 1:
                open_col = self.get_column_name(stock_data, ['开盘', 'open', 'Open', 'OPEN'])
                close_col = self.get_column_name(stock_data, ['收盘', 'close', 'Close', 'CLOSE'])
                if open_col and close_col:
                    daily_change = (stock_data[close_col].iloc[-1] / stock_data[open_col].iloc[-1] - 1) * 100
            
            # 3. 封板强度（使用量比）
            volume_ratio = 1
            if 'VOLUME_MA5' in stock_data.columns:
                volume_ratio = stock_data['成交量'].iloc[-1] / stock_data['VOLUME_MA5'].iloc[-1] if stock_data['VOLUME_MA5'].iloc[-1] > 0 else 1
            
            # 4. 龙头带动效应（板块内率先涨停）
            leading_effect = self._estimate_leading_effect(stock_data)
            
            # 综合龙头效应
            dragon_effect = (
                min(limit_up_days, 5) / 5 * 0.4 +            # 连板天数权重40%
                min(max(daily_change, 0), 10) / 10 * 0.3 +   # 涨幅权重30%，只考虑正涨幅
                min(volume_ratio, 3) / 3 * 0.2 +             # 量比权重20%
                leading_effect * 0.1                         # 带动效应权重10%
            )
            
            return max(0, min(1, dragon_effect))  # 确保在0-1范围内
            
        except Exception as e:
            self.logger.warning(f"计算龙头效应失败: {e}")
            return 0.4
    
    def calculate_trend_strength(self, stock_data, period=20):
        """计算趋势强度"""
        if len(stock_data) < period:
            return 0.5
            
        try:
            # 简单趋势强度计算：价格在均线上方的程度
            ma = stock_data['MA20'].iloc[-1] if 'MA20' in stock_data.columns else stock_data['收盘'].rolling(period).mean().iloc[-1]
            above_ma = stock_data['收盘'] > stock_data['收盘'].rolling(period).mean()
            trend_strength = above_ma.astype(int).iloc[-10:].mean() if len(above_ma) >= 10 else 0.5
            
            # 考虑趋势斜率
            recent_prices = stock_data['收盘'].iloc[-period:]
            if len(recent_prices) > 1:
                x = np.arange(len(recent_prices))
                slope = np.polyfit(x, recent_prices, 1)[0]
                price_mean = np.mean(recent_prices)
                slope_factor = min(max(slope / price_mean * period, 0), 1) if price_mean > 0 else 0.5
            else:
                slope_factor = 0.5
            
            # 均线排列得分
            ma_arrangement = self._calculate_ma_arrangement(stock_data)
            
            # 综合趋势强度
            combined_trend = trend_strength * 0.5 + slope_factor * 0.3 + ma_arrangement * 0.2
            
            return max(0, min(1, combined_trend))  # 确保在0-1范围内
            
        except Exception as e:
            self.logger.warning(f"计算趋势强度失败: {e}")
            return 0.4
    
    def calculate_price_volume_health(self, stock_data):
        """计算量价健康度"""
        if len(stock_data) < 10:
            return 0.5
            
        try:
            # 1. 量价配合度
            price_changes = stock_data['PRICE_CHANGE'].dropna()
            volume_changes = stock_data['成交量'].pct_change().dropna()
            
            # 计算量价相关系数
            if len(price_changes) > 5 and len(volume_changes) > 5:
                valid_data = pd.concat([price_changes, volume_changes], axis=1).dropna()
                if len(valid_data) > 5:
                    correlation = valid_data.iloc[:, 0].corr(valid_data.iloc[:, 1])
                else:
                    correlation = 0
            else:
                correlation = 0
            
            # 2. 异常成交量检测
            vol_ma20 = stock_data['VOLUME_MA20'].iloc[-1] if 'VOLUME_MA20' in stock_data.columns else stock_data['成交量'].rolling(20).mean().iloc[-1]
            vol_std20 = stock_data['成交量'].rolling(20).std().iloc[-1]
            last_volume = stock_data['成交量'].iloc[-1]
            
            # 成交量是否异常（超过2倍标准差）
            volume_anomaly = 1
            if vol_ma20 > 0 and vol_std20 > 0 and not pd.isna(vol_ma20) and not pd.isna(vol_std20):
                if last_volume > vol_ma20 + 2 * vol_std20:
                    volume_anomaly = 0.3  # 异常成交量惩罚
            
            # 3. 量价背离检测
            divergence_score = self._detect_price_volume_divergence(stock_data)
            
            # 综合量价健康度
            pv_health = (
                (correlation + 1) / 2 * 0.4 +    # 量价相关性权重40%，转换为0-1范围
                volume_anomaly * 0.3 +           # 异常成交量权重30%
                divergence_score * 0.3           # 背离检测权重30%
            )
            
            return max(0, min(1, pv_health))  # 确保在0-1范围内
            
        except Exception as e:
            self.logger.warning(f"计算量价健康度失败: {e}")
            return 0.4
    
    def calculate_price_action_health(self, stock_data):
        """计算价格行为健康度"""
        if len(stock_data) < 10:
            return 0.5
            
        try:
            # 1. 价格平滑度（避免异常波动）
            returns = stock_data['PRICE_CHANGE'].dropna()
            outlier_ratio = (returns.abs() > 0.1).sum() / len(returns) if len(returns) > 0 else 0
            
            # 2. 跳空情况
            if len(stock_data) >= 2:
                gaps = (stock_data['开盘'].iloc[1:] / stock_data['收盘'].iloc[:-1].values - 1).abs()
                gap_ratio = (gaps > 0.05).sum() / len(gaps) if len(gaps) > 0 else 0
            else:
                gap_ratio = 0
            
            # 3. 上下影线比例
            if all(col in stock_data.columns for col in ['最高', '最低', '收盘', '开盘']):
                upper_shadows = (stock_data['最高'] - np.maximum(stock_data['收盘'], stock_data['开盘'])) / stock_data['收盘']
                lower_shadows = (np.minimum(stock_data['收盘'], stock_data['开盘']) - stock_data['最低']) / stock_data['收盘']
                shadow_ratio = (upper_shadows.mean() + lower_shadows.mean()) / 2
            else:
                shadow_ratio = 0.02  # 默认值
            
            # 4. K线形态健康度
            candle_health = self._analyze_candle_patterns(stock_data)
            
            # 综合价格行为健康度
            pa_health = (
                (1 - min(outlier_ratio, 0.2) / 0.2) * 0.3 +      # 异常波动权重30%
                (1 - min(gap_ratio, 0.2) / 0.2) * 0.2 +          # 跳空缺口权重20%
                (1 - min(shadow_ratio, 0.05) / 0.05) * 0.2 +     # 影线比例权重20%
                candle_health * 0.3                              # K线形态权重30%
            )
            
            return max(0, min(1, pa_health))  # 确保在0-1范围内
            
        except Exception as e:
            self.logger.warning(f"计算价格行为健康度失败: {e}")
            return 0.4
    
    def calculate_industry_rank(self, stock_data, industry_data):
        """计算行业排名"""
        # 这里简化处理，实际应用中需要行业内的详细比较
        try:
            if len(stock_data) >= 5:
                stock_return = (stock_data['收盘'].iloc[-1] / stock_data['收盘'].iloc[-5] - 1) * 100
                # 基于收益率估算排名
                rank_score = min(max(stock_return / 20 + 0.5, 0), 1)
                return rank_score
            else:
                return 0.5
        except:
            return 0.5
    
    def classify_dragon_type(self, factors):
        """根据因子得分分类龙头类型"""
        try:
            strength = factors.get('strength', 0)
            capital = factors.get('capital', 0)
            timing = factors.get('timing', 0)
            position = factors.get('position', 0)
            quality = factors.get('quality', 0)
            momentum = factors.get('momentum', 0)
            
            # 空间龙：强度因子高，资金因子高，动量强
            if strength > 0.7 and capital > 0.7 and momentum > 0.6:
                return "空间龙"
            # 日内龙：时机因子高，资金因子高，强度适中
            elif timing > 0.7 and capital > 0.7 and strength > 0.5:
                return "日内龙"
            # 中军龙：质量因子高，地位因子高，波动小
            elif quality > 0.7 and position > 0.7 and factors.get('volatility', 0) < 0.3:
                return "中军龙"
            # 趋势龙：所有因子均衡，动量持续
            elif min(strength, capital, timing, position, quality, momentum) > 0.6:
                return "趋势龙"
            # 资金龙：资金因子特别突出
            elif capital > 0.8 and strength > 0.6:
                return "资金龙"
            else:
                return "潜力股"
        except:
            return "其他"
    
    # 新增辅助方法
    def _calculate_breakthrough_strength(self, stock_data):
        """计算突破强度"""
        try:
            # 检查是否突破关键均线
            breakthroughs = 0
            if 'MA20' in stock_data.columns and 'MA60' in stock_data.columns:
                current_price = stock_data['收盘'].iloc[-1]
                ma20 = stock_data['MA20'].iloc[-1]
                ma60 = stock_data['MA60'].iloc[-1]
                
                if current_price > ma20 > ma60:
                    breakthroughs += 0.5
                if current_price > ma60 and stock_data['收盘'].iloc[-2] <= ma60:
                    breakthroughs += 0.5
            
            return breakthroughs
        except:
            return 0
    
    def _calculate_capital_flow(self, stock_data):
        """计算资金流向"""
        try:
            # 简化版资金流向计算
            price_change = stock_data['PRICE_CHANGE'].iloc[-1] * 100 if len(stock_data) >= 2 else 0
            volume_ratio = stock_data['成交量'].iloc[-1] / stock_data['VOLUME_MA5'].iloc[-1] if 'VOLUME_MA5' in stock_data.columns else 1
            
            capital_flow = price_change * np.log(volume_ratio + 1)
            normalized_flow = min(abs(capital_flow), 5) / 5 * (1 if capital_flow > 0 else 0.5)
            
            return normalized_flow
        except:
            return 0.5
    
    def _estimate_big_order_flow(self, stock_data):
        """估算大单净流入"""
        # 简化版大单估算
        try:
            volume_ratio = stock_data['成交量'].iloc[-1] / stock_data['VOLUME_MA20'].iloc[-1] if 'VOLUME_MA20' in stock_data.columns else 1
            price_change = stock_data['PRICE_CHANGE'].iloc[-1] * 100 if len(stock_data) >= 2 else 0
            
            # 量大价涨视为大单流入
            if volume_ratio > 1.5 and price_change > 1:
                return 0.8
            elif volume_ratio > 2 and price_change > 0:
                return 0.9
            else:
                return 0.5
        except:
            return 0.5
    
    def _calculate_market_sentiment(self, market_data):
        """计算市场情绪"""
        if market_data is None or len(market_data) < 5:
            return 0.5
        
        try:
            # 简化版市场情绪计算
            if '收盘' in market_data.columns:
                market_return = (market_data['收盘'].iloc[-1] / market_data['收盘'].iloc[-5] - 1) * 100
                sentiment = min(max(market_return / 10 + 0.5, 0), 1)
                return sentiment
            else:
                return 0.5
        except:
            return 0.5
    
    def _calculate_launch_timing(self, stock_data, industry_data):
        """计算启动时机"""
        # 简化版启动时机计算
        try:
            # 检查是否在行业启动初期
            recent_growth = (stock_data['收盘'].iloc[-1] / stock_data['收盘'].iloc[-5] - 1) * 100 if len(stock_data) >= 5 else 0
            if recent_growth > 10:
                return 0.8
            elif recent_growth > 5:
                return 0.6
            else:
                return 0.4
        except:
            return 0.5
    
    def _calculate_technical_timing(self, stock_data):
        """计算技术面时机"""
        try:
            timing_score = 0
            
            # 金叉检测
            if 'MA5' in stock_data.columns and 'MA20' in stock_data.columns:
                if (stock_data['MA5'].iloc[-1] > stock_data['MA20'].iloc[-1] and 
                    stock_data['MA5'].iloc[-2] <= stock_data['MA20'].iloc[-2]):
                    timing_score += 0.5
            
            # 突破检测
            if '最高' in stock_data.columns:
                recent_high = stock_data['最高'].iloc[-20:-1].max() if len(stock_data) > 20 else stock_data['最高'].iloc[:-1].max()
                if stock_data['收盘'].iloc[-1] > recent_high:
                    timing_score += 0.5
            
            return timing_score
        except:
            return 0.5
    
    def _calculate_industry_relative_strength(self, stock_data, industry_data):
        """计算行业相对强度"""
        # 简化版相对强度计算
        return 0.6  # 默认值
    
    def _estimate_fundamental_health(self, stock_data):
        """估算基本面健康度"""
        # 简化版基本面评估
        try:
            # 基于波动率和趋势稳定性
            volatility = stock_data['PRICE_CHANGE'].std() * np.sqrt(252)
            if volatility < 0.3:
                return 0.7
            elif volatility < 0.5:
                return 0.5
            else:
                return 0.3
        except:
            return 0.5
    
    def _calculate_momentum_persistence(self, stock_data):
        """计算动量持续性"""
        try:
            # 检查近期是否持续上涨
            positive_days = (stock_data['PRICE_CHANGE'].iloc[-5:] > 0).sum() if len(stock_data) >= 5 else 0
            return positive_days / 5
        except:
            return 0.5
    
    def _calculate_momentum_acceleration(self, stock_data):
        """计算动量加速度"""
        try:
            if len(stock_data) < 10:
                return 0.5
            
            # 比较近期动量变化
            momentum_5d = (stock_data['收盘'].iloc[-1] / stock_data['收盘'].iloc[-5] - 1) * 100
            momentum_10d = (stock_data['收盘'].iloc[-1] / stock_data['收盘'].iloc[-10] - 1) * 100
            
            # 计算加速度
            acceleration = (momentum_5d / 5) - (momentum_10d / 10)
            normalized_acceleration = min(max(acceleration / 2 + 0.5, 0), 1)
            
            return normalized_acceleration
        except:
            return 0.5
    
    def _calculate_ma_arrangement(self, stock_data):
        """计算均线排列得分"""
        try:
            if 'MA5' not in stock_data.columns or 'MA10' not in stock_data.columns or 'MA20' not in stock_data.columns:
                return 0.5
            
            ma5 = stock_data['MA5'].iloc[-1]
            ma10 = stock_data['MA10'].iloc[-1]
            ma20 = stock_data['MA20'].iloc[-1]
            
            # 多头排列得分
            if ma5 > ma10 > ma20:
                return 0.9
            elif ma5 > ma10 and ma10 > ma20:
                return 0.7
            else:
                return 0.3
        except:
            return 0.5
    
    def _detect_price_volume_divergence(self, stock_data):
        """检测量价背离"""
        try:
            if len(stock_data) < 10:
                return 0.5
            
            # 简化版量价背离检测
            recent_price_trend = stock_data['收盘'].iloc[-5:].mean() - stock_data['收盘'].iloc[-10:-5].mean()
            recent_volume_trend = stock_data['成交量'].iloc[-5:].mean() - stock_data['成交量'].iloc[-10:-5].mean()
            
            # 价格涨但量缩，或价格跌但量增，视为背离
            if (recent_price_trend > 0 and recent_volume_trend < 0) or (recent_price_trend < 0 and recent_volume_trend > 0):
                return 0.3  # 背离惩罚
            else:
                return 0.8  # 健康状态
        except:
            return 0.5
    
    def _analyze_candle_patterns(self, stock_data):
        """分析K线形态"""
        try:
            health_score = 0.5
            
            # 检查最近几根K线的形态
            for i in range(1, min(4, len(stock_data))):
                candle = stock_data.iloc[-i]
                body_ratio = abs(candle['收盘'] - candle['开盘']) / (candle['最高'] - candle['最低']) if (candle['最高'] - candle['最低']) > 0 else 0
                
                # 实体较大且方向明确的K线得分高
                if body_ratio > 0.6:
                    if candle['收盘'] > candle['开盘']:
                        health_score += 0.1  # 阳线加分
                    else:
                        health_score -= 0.05  # 阴线减分
                # 十字星或影线过长减分
                elif body_ratio < 0.3:
                    health_score -= 0.05
            
            return max(0.2, min(0.8, health_score))
        except:
            return 0.5
    
    def _estimate_leading_effect(self, stock_data):
        """估算龙头带动效应"""
        # 简化版带动效应估算
        try:
            # 连板股通常有带动效应
            limit_up_count = 0
            for i in range(1, min(4, len(stock_data))):
                if self.is_limit_up(stock_data.iloc[-i]):
                    limit_up_count += 1
            
            return min(limit_up_count / 3, 1)
        except:
            return 0.5