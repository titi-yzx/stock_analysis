import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, Tuple, List
from datetime import datetime, timedelta

class AdvancedTechnicalAnalyzer:
    """高级技术分析类 - 专为A股龙头股优化"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # 技术指标参数配置
        self.indicator_params = {
            'rsi_period': 14,
            'macd_fast': 12,
            'macd_slow': 26,
            'macd_signal': 9,
            'bollinger_period': 20,
            'bollinger_std': 2,
            'atr_period': 14,
            'kdj_period': 9,
            'volume_ma_periods': [5, 20],
            'price_ma_periods': [5, 10, 20, 60]
        }
    
    def calculate_all_indicators(self, data: pd.DataFrame) -> Dict[str, Any]:
        """计算所有技术指标 - 增强版"""
        try:
            indicators = {}
            
            # 基础数据验证
            if data is None or len(data) < 20:
                self.logger.warning("数据不足，无法计算技术指标")
                return {}
            
            # 确保必要的列存在
            necessary_columns = ['收盘', '开盘', '最高', '最低', '成交量']
            missing_columns = [col for col in necessary_columns if col not in data.columns]
            if missing_columns:
                self.logger.warning(f"数据缺少必要列: {missing_columns}")
                return {}
            
            # 趋势指标
            indicators['trend'] = self._calculate_trend_indicators(data)
            
            # 动量指标
            indicators['momentum'] = self._calculate_momentum_indicators(data)
            
            # 波动率指标
            indicators['volatility'] = self._calculate_volatility_indicators(data)
            
            # 成交量指标
            indicators['volume'] = self._calculate_volume_indicators(data)
            
            # 支撑阻力指标
            indicators['support_resistance'] = self._calculate_support_resistance(data)
            
            # 形态识别
            indicators['patterns'] = self._identify_chart_patterns(data)
            
            # 综合技术评分
            indicators['technical_score'] = self._calculate_technical_score(indicators)
            
            self.logger.info("技术指标计算完成")
            return indicators
            
        except Exception as e:
            self.logger.error(f"技术指标计算失败: {e}")
            return {}
    
    def _calculate_trend_indicators(self, data: pd.DataFrame) -> Dict[str, pd.Series]:
        """计算趋势指标 - 增强版"""
        trend_indicators = {}
        
        try:
            close_prices = data['收盘']
            
            # 移动平均线
            for period in self.indicator_params['price_ma_periods']:
                trend_indicators[f'ma{period}'] = close_prices.rolling(period).mean()
            
            # 指数移动平均线
            trend_indicators['ema12'] = close_prices.ewm(span=12).mean()
            trend_indicators['ema26'] = close_prices.ewm(span=26).mean()
            trend_indicators['ema50'] = close_prices.ewm(span=50).mean()
            
            # 均线排列得分
            trend_indicators['ma_arrangement'] = self._calculate_ma_arrangement_score(data)
            
            # 趋势方向
            trend_indicators['trend_direction'] = self._calculate_trend_direction(data)
            
            # 趋势强度
            trend_indicators['trend_strength'] = self._calculate_trend_strength(data)
            
            # 自适应移动平均线
            trend_indicators['ama'] = self._calculate_adaptive_ma(data)
            
        except Exception as e:
            self.logger.warning(f"计算趋势指标失败: {e}")
        
        return trend_indicators
    
    def _calculate_momentum_indicators(self, data: pd.DataFrame) -> Dict[str, pd.Series]:
        """计算动量指标 - 增强版"""
        momentum_indicators = {}
        
        try:
            close_prices = data['收盘']
            high_prices = data['最高']
            low_prices = data['最低']
            
            # RSI
            momentum_indicators['rsi'] = self._calculate_rsi(close_prices)
            
            # MACD
            macd, signal, histogram = self._calculate_macd(close_prices)
            momentum_indicators['macd'] = macd
            momentum_indicators['macd_signal'] = signal
            momentum_indicators['macd_histogram'] = histogram
            
            # KDJ (随机指标)
            k, d, j = self._calculate_kdj(high_prices, low_prices, close_prices)
            momentum_indicators['kdj_k'] = k
            momentum_indicators['kdj_d'] = d
            momentum_indicators['kdj_j'] = j
            
            # 威廉指标
            momentum_indicators['williams_r'] = self._calculate_williams_r(high_prices, low_prices, close_prices)
            
            # CCI (商品通道指数)
            momentum_indicators['cci'] = self._calculate_cci(high_prices, low_prices, close_prices)
            
            # 动量
            momentum_indicators['momentum'] = close_prices.diff(10)
            
            # 价格加速度
            momentum_indicators['price_acceleration'] = self._calculate_price_acceleration(close_prices)
            
        except Exception as e:
            self.logger.warning(f"计算动量指标失败: {e}")
        
        return momentum_indicators
    
    def _calculate_volatility_indicators(self, data: pd.DataFrame) -> Dict[str, pd.Series]:
        """计算波动率指标 - 增强版"""
        volatility_indicators = {}
        
        try:
            close_prices = data['收盘']
            high_prices = data['最高']
            low_prices = data['最低']
            
            # 布林带
            bb_upper, bb_middle, bb_lower = self._calculate_bollinger_bands(close_prices)
            volatility_indicators['bollinger_upper'] = bb_upper
            volatility_indicators['bollinger_middle'] = bb_middle
            volatility_indicators['bollinger_lower'] = bb_lower
            
            # 布林带宽度
            volatility_indicators['bollinger_width'] = (bb_upper - bb_lower) / bb_middle
            
            # 布林带位置
            volatility_indicators['bollinger_position'] = (close_prices - bb_lower) / (bb_upper - bb_lower)
            
            # ATR (平均真实范围)
            volatility_indicators['atr'] = self._calculate_atr(high_prices, low_prices, close_prices)
            
            # 真实波动幅度均值
            volatility_indicators['atr_percent'] = volatility_indicators['atr'] / close_prices
            
            # 历史波动率
            volatility_indicators['historical_volatility'] = self._calculate_historical_volatility(close_prices)
            
            # 钱德动量摆动指标
            volatility_indicators['chandelier_exit'] = self._calculate_chandelier_exit(high_prices, low_prices, close_prices)
            
        except Exception as e:
            self.logger.warning(f"计算波动率指标失败: {e}")
        
        return volatility_indicators
    
    def _calculate_volume_indicators(self, data: pd.DataFrame) -> Dict[str, pd.Series]:
        """计算成交量指标 - 增强版"""
        volume_indicators = {}
        
        try:
            volume = data['成交量']
            close_prices = data['收盘']
            high_prices = data['最高']
            low_prices = data['最低']
            
            # 成交量均线
            for period in self.indicator_params['volume_ma_periods']:
                volume_indicators[f'volume_ma{period}'] = volume.rolling(period).mean()
            
            # 量比
            volume_indicators['volume_ratio'] = volume / volume_indicators['volume_ma5']
            
            # OBV (能量潮)
            volume_indicators['obv'] = self._calculate_obv(close_prices, volume)
            
            # 累积/派发线
            volume_indicators['adl'] = self._calculate_adl(high_prices, low_prices, close_prices, volume)
            
            # 资金流量指数
            volume_indicators['mfi'] = self._calculate_mfi(high_prices, low_prices, close_prices, volume)
            
            # 成交量加权平均价
            volume_indicators['vwap'] = self._calculate_vwap(high_prices, low_prices, close_prices, volume)
            
            # 量价趋势
            volume_indicators['volume_price_trend'] = self._calculate_volume_price_trend(close_prices, volume)
            
            # 异常成交量检测
            volume_indicators['volume_anomaly'] = self._detect_volume_anomalies(volume)
            
        except Exception as e:
            self.logger.warning(f"计算成交量指标失败: {e}")
        
        return volume_indicators
    
    def _calculate_support_resistance(self, data: pd.DataFrame) -> Dict[str, Any]:
        """计算支撑阻力位 - 增强版"""
        support_resistance = {}
        
        try:
            close_prices = data['收盘']
            high_prices = data['最高']
            low_prices = data['最低']
            
            # 近期高点和低点
            lookback_period = 20
            support_resistance['recent_high'] = high_prices.rolling(lookback_period).max().iloc[-1]
            support_resistance['recent_low'] = low_prices.rolling(lookback_period).min().iloc[-1]
            
            # 心理价位支撑阻力
            current_price = close_prices.iloc[-1]
            support_resistance['psychological_levels'] = self._calculate_psychological_levels(current_price)
            
            # 斐波那契回撤位
            if len(data) >= 60:
                support_resistance['fibonacci'] = self._calculate_fibonacci_levels(data)
            
            # 枢轴点
            support_resistance['pivot_points'] = self._calculate_pivot_points(high_prices, low_prices, close_prices)
            
            # 动态支撑阻力
            support_resistance['dynamic_levels'] = self._calculate_dynamic_support_resistance(data)
            
        except Exception as e:
            self.logger.warning(f"计算支撑阻力失败: {e}")
        
        return support_resistance
    
    def _identify_chart_patterns(self, data: pd.DataFrame) -> Dict[str, Any]:
        """识别图表形态 - 专为龙头股优化"""
        patterns = {}
        
        try:
            close_prices = data['收盘']
            high_prices = data['最高']
            low_prices = data['最低']
            volume = data['成交量']
            
            # 突破形态
            patterns['breakout'] = self._detect_breakout_pattern(data)
            
            # 连续涨停形态
            patterns['limit_up_series'] = self._detect_limit_up_series(data)
            
            # 量价配合形态
            patterns['volume_price_pattern'] = self._analyze_volume_price_pattern(data)
            
            # 龙头启动形态
            patterns['dragon_launch'] = self._detect_dragon_launch_pattern(data)
            
            # 趋势延续形态
            patterns['trend_continuation'] = self._detect_trend_continuation(data)
            
            # 反转形态
            patterns['reversal'] = self._detect_reversal_patterns(data)
            
        except Exception as e:
            self.logger.warning(f"识别图表形态失败: {e}")
        
        return patterns
    
    def _calculate_technical_score(self, indicators: Dict[str, Any]) -> float:
        """计算综合技术评分"""
        try:
            score_components = {}
            
            # 趋势得分 (30%)
            trend_score = self._calculate_trend_component_score(indicators['trend'])
            score_components['trend'] = trend_score * 0.3
            
            # 动量得分 (25%)
            momentum_score = self._calculate_momentum_component_score(indicators['momentum'])
            score_components['momentum'] = momentum_score * 0.25
            
            # 成交量得分 (20%)
            volume_score = self._calculate_volume_component_score(indicators['volume'])
            score_components['volume'] = volume_score * 0.2
            
            # 波动率得分 (15%)
            volatility_score = self._calculate_volatility_component_score(indicators['volatility'])
            score_components['volatility'] = volatility_score * 0.15
            
            # 形态得分 (10%)
            pattern_score = self._calculate_pattern_component_score(indicators['patterns'])
            score_components['pattern'] = pattern_score * 0.1
            
            # 综合得分
            total_score = sum(score_components.values())
            
            return max(0, min(1, total_score))
            
        except Exception as e:
            self.logger.warning(f"计算技术评分失败: {e}")
            return 0.5
    
    # ==================== 具体指标计算方法 ====================
    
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
    
    def _calculate_kdj(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """计算KDJ指标"""
        lowest_low = low.rolling(window=period).min()
        highest_high = high.rolling(window=period).max()
        
        rsv = (close - lowest_low) / (highest_high - lowest_low) * 100
        k = rsv.ewm(com=2).mean()
        d = k.ewm(com=2).mean()
        j = 3 * k - 2 * d
        
        return k, d, j
    
    def _calculate_williams_r(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """计算威廉指标"""
        highest_high = high.rolling(window=period).max()
        lowest_low = low.rolling(window=period).min()
        williams_r = (highest_high - close) / (highest_high - lowest_low) * -100
        return williams_r
    
    def _calculate_cci(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
        """计算CCI指标"""
        tp = (high + low + close) / 3
        sma_tp = tp.rolling(window=period).mean()
        mad = tp.rolling(window=period).apply(lambda x: np.mean(np.abs(x - np.mean(x))))
        cci = (tp - sma_tp) / (0.015 * mad)
        return cci
    
    def _calculate_bollinger_bands(self, prices: pd.Series, period: int = 20, std: int = 2) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """计算布林带"""
        middle_band = prices.rolling(period).mean()
        std_dev = prices.rolling(period).std()
        upper_band = middle_band + (std_dev * std)
        lower_band = middle_band - (std_dev * std)
        return upper_band, middle_band, lower_band
    
    def _calculate_atr(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """计算ATR"""
        high_low = high - low
        high_close = np.abs(high - close.shift())
        low_close = np.abs(low - close.shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        atr = true_range.rolling(period).mean()
        return atr
    
    def _calculate_obv(self, close: pd.Series, volume: pd.Series) -> pd.Series:
        """计算OBV"""
        price_change = close.diff()
        obv = (np.sign(price_change) * volume).fillna(0).cumsum()
        return obv
    
    def _calculate_adl(self, high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
        """计算累积/派发线"""
        clv = ((close - low) - (high - close)) / (high - low)
        clv = clv.fillna(0)
        adl = (clv * volume).cumsum()
        return adl
    
    def _calculate_mfi(self, high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 14) -> pd.Series:
        """计算资金流量指数"""
        typical_price = (high + low + close) / 3
        money_flow = typical_price * volume
        
        positive_flow = ((typical_price > typical_price.shift(1)) * money_flow).rolling(window=period).sum()
        negative_flow = ((typical_price < typical_price.shift(1)) * money_flow).rolling(window=period).sum()
        
        mfi = 100 - (100 / (1 + positive_flow / negative_flow))
        return mfi
    
    def _calculate_vwap(self, high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
        """计算成交量加权平均价"""
        typical_price = (high + low + close) / 3
        vwap = (typical_price * volume).cumsum() / volume.cumsum()
        return vwap
    
    def _calculate_historical_volatility(self, prices: pd.Series, period: int = 20) -> pd.Series:
        """计算历史波动率"""
        returns = np.log(prices / prices.shift(1))
        volatility = returns.rolling(window=period).std() * np.sqrt(252)
        return volatility
    
    def _calculate_chandelier_exit(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 22, multiplier: float = 3) -> pd.Series:
        """计算钱德动量摆动指标"""
        atr = self._calculate_atr(high, low, close, period)
        highest_high = high.rolling(window=period).max()
        chandelier_exit = highest_high - atr * multiplier
        return chandelier_exit
    
    def _calculate_ma_arrangement_score(self, data: pd.DataFrame) -> pd.Series:
        """计算均线排列得分"""
        close = data['收盘']
        ma5 = close.rolling(5).mean()
        ma10 = close.rolling(10).mean()
        ma20 = close.rolling(20).mean()
        ma60 = close.rolling(60).mean()
        
        # 多头排列得分
        bullish_arrangement = (ma5 > ma10) & (ma10 > ma20) & (ma20 > ma60)
        # 空头排列得分
        bearish_arrangement = (ma5 < ma10) & (ma10 < ma20) & (ma20 < ma60)
        
        arrangement_score = bullish_arrangement.astype(int) - bearish_arrangement.astype(int)
        return arrangement_score
    
    def _calculate_trend_direction(self, data: pd.DataFrame) -> pd.Series:
        """计算趋势方向"""
        close = data['收盘']
        ma20 = close.rolling(20).mean()
        ma60 = close.rolling(60).mean()
        
        # 1: 上升趋势, -1: 下降趋势, 0: 震荡
        trend_direction = np.where(ma20 > ma60, 1, np.where(ma20 < ma60, -1, 0))
        return pd.Series(trend_direction, index=close.index)
    
    def _calculate_trend_strength(self, data: pd.DataFrame) -> pd.Series:
        """计算趋势强度"""
        close = data['收盘']
        ma20 = close.rolling(20).mean()
        
        # 价格在MA20上方的比例
        above_ma20 = (close > ma20).rolling(20).mean()
        # 趋势斜率
        trend_slope = ma20.diff(5) / ma20
        
        trend_strength = (above_ma20 * 0.7 + np.minimum(np.abs(trend_slope) * 10, 0.3))
        return trend_strength
    
    def _calculate_adaptive_ma(self, data: pd.DataFrame) -> pd.Series:
        """计算自适应移动平均线"""
        close = data['收盘']
        volatility = close.pct_change().rolling(10).std()
        
        # 基于波动率调整周期
        adaptive_period = np.where(volatility > 0.02, 10, 
                                 np.where(volatility > 0.01, 20, 30))
        
        ama = close.rolling(window=adaptive_period.astype(int)).mean()
        return ama
    
    def _calculate_price_acceleration(self, prices: pd.Series) -> pd.Series:
        """计算价格加速度"""
        momentum_1 = prices.diff(5)
        momentum_2 = prices.diff(10)
        acceleration = momentum_1 - momentum_2.shift(5)
        return acceleration
    
    def _calculate_volume_price_trend(self, close: pd.Series, volume: pd.Series) -> pd.Series:
        """计算量价趋势"""
        price_change = close.pct_change()
        volume_change = volume.pct_change()
        vpt = (price_change * volume_change).cumsum()
        return vpt
    
    def _detect_volume_anomalies(self, volume: pd.Series) -> pd.Series:
        """检测异常成交量"""
        volume_ma20 = volume.rolling(20).mean()
        volume_std20 = volume.rolling(20).std()
        
        volume_zscore = (volume - volume_ma20) / volume_std20
        volume_anomaly = np.abs(volume_zscore) > 2
        
        return volume_anomaly.astype(int)
    
    def _calculate_psychological_levels(self, current_price: float) -> Dict[str, float]:
        """计算心理价位"""
        # 整数值
        round_level = np.round(current_price)
        
        # 关键心理价位
        levels = {
            'round_support': round_level - 1,
            'round_resistance': round_level + 1,
            'half_level': round_level + 0.5,
            'quarter_level': round_level + 0.25
        }
        
        return levels
    
    def _calculate_fibonacci_levels(self, data: pd.DataFrame) -> Dict[str, float]:
        """计算斐波那契回撤位"""
        if len(data) < 60:
            return {}
        
        # 取最近60个交易日的最高点和最低点
        recent_high = data['最高'].iloc[-60:].max()
        recent_low = data['最低'].iloc[-60:].min()
        
        price_range = recent_high - recent_low
        
        fib_levels = {
            'fib_0': recent_high,
            'fib_0.236': recent_high - 0.236 * price_range,
            'fib_0.382': recent_high - 0.382 * price_range,
            'fib_0.5': recent_high - 0.5 * price_range,
            'fib_0.618': recent_high - 0.618 * price_range,
            'fib_0.786': recent_high - 0.786 * price_range,
            'fib_1': recent_low
        }
        
        return fib_levels
    
    def _calculate_pivot_points(self, high: pd.Series, low: pd.Series, close: pd.Series) -> Dict[str, float]:
        """计算枢轴点"""
        latest_high = high.iloc[-1]
        latest_low = low.iloc[-1]
        latest_close = close.iloc[-1]
        
        pivot = (latest_high + latest_low + latest_close) / 3
        
        pivot_levels = {
            'pivot': pivot,
            'r1': 2 * pivot - latest_low,
            'r2': pivot + (latest_high - latest_low),
            'r3': latest_high + 2 * (pivot - latest_low),
            's1': 2 * pivot - latest_high,
            's2': pivot - (latest_high - latest_low),
            's3': latest_low - 2 * (latest_high - pivot)
        }
        
        return pivot_levels
    
    def _calculate_dynamic_support_resistance(self, data: pd.DataFrame) -> Dict[str, float]:
        """计算动态支撑阻力"""
        close = data['收盘']
        high = data['最高']
        low = data['最低']
        
        # 基于布林带的动态水平
        bb_upper, bb_middle, bb_lower = self._calculate_bollinger_bands(close)
        
        dynamic_levels = {
            'dynamic_resistance': bb_upper.iloc[-1],
            'dynamic_support': bb_lower.iloc[-1],
            'moving_average_support': close.rolling(20).mean().iloc[-1]
        }
        
        return dynamic_levels
    
    # ==================== 形态识别方法 ====================
    
    def _detect_breakout_pattern(self, data: pd.DataFrame) -> Dict[str, Any]:
        """检测突破形态"""
        try:
            close = data['收盘']
            high = data['最高']
            volume = data['成交量']
            
            # 近期高点突破
            recent_high = high.rolling(20).max().iloc[-2]
            current_high = high.iloc[-1]
            
            # 成交量放大
            volume_ma5 = volume.rolling(5).mean().iloc[-1]
            current_volume = volume.iloc[-1]
            
            breakout_detected = (current_high > recent_high) and (current_volume > volume_ma5 * 1.5)
            
            return {
                'detected': breakout_detected,
                'breakout_level': recent_high,
                'current_level': current_high,
                'volume_confirmation': current_volume > volume_ma5 * 1.5
            }
            
        except Exception as e:
            self.logger.warning(f"检测突破形态失败: {e}")
            return {'detected': False}
    
    def _detect_limit_up_series(self, data: pd.DataFrame) -> Dict[str, Any]:
        """检测连续涨停形态"""
        try:
            limit_up_count = 0
            for i in range(1, min(6, len(data))):
                if self._is_limit_up(data.iloc[-i]):
                    limit_up_count += 1
                else:
                    break
            
            return {
                'count': limit_up_count,
                'detected': limit_up_count >= 2,
                'strength': min(limit_up_count / 5, 1)
            }
            
        except Exception as e:
            self.logger.warning(f"检测连续涨停失败: {e}")
            return {'count': 0, 'detected': False, 'strength': 0}
    
    def _analyze_volume_price_pattern(self, data: pd.DataFrame) -> Dict[str, Any]:
        """分析量价配合形态"""
        try:
            close = data['收盘']
            volume = data['成交量']
            
            # 量价齐升
            price_up = close.iloc[-1] > close.iloc[-5]
            volume_up = volume.iloc[-1] > volume.rolling(5).mean().iloc[-1]
            
            # 量价背离
            price_trend = close.iloc[-5:].mean() - close.iloc[-10:-5].mean()
            volume_trend = volume.iloc[-5:].mean() - volume.iloc[-10:-5].mean()
            divergence = (price_trend > 0 and volume_trend < 0) or (price_trend < 0 and volume_trend > 0)
            
            return {
                'volume_price_rising': price_up and volume_up,
                'divergence': divergence,
                'volume_confirmation': volume_up
            }
            
        except Exception as e:
            self.logger.warning(f"分析量价形态失败: {e}")
            return {'volume_price_rising': False, 'divergence': False, 'volume_confirmation': False}
    
    def _detect_dragon_launch_pattern(self, data: pd.DataFrame) -> Dict[str, Any]:
        """检测龙头启动形态"""
        try:
            close = data['收盘']
            volume = data['成交量']
            high = data['最高']
            low = data['最低']
            
            # 价格突破
            price_breakout = close.iloc[-1] > close.rolling(20).max().iloc[-2]
            
            # 成交量爆发
            volume_surge = volume.iloc[-1] > volume.rolling(20).mean().iloc[-1] * 2
            
            # 波动率增加
            volatility = close.pct_change().std()
            avg_volatility = close.pct_change().rolling(20).std().mean()
            volatility_increase = volatility > avg_volatility * 1.2
            
            return {
                'detected': price_breakout and volume_surge,
                'price_breakout': price_breakout,
                'volume_surge': volume_surge,
                'volatility_increase': volatility_increase,
                'composite_score': (price_breakout + volume_surge + volatility_increase) / 3
            }
            
        except Exception as e:
            self.logger.warning(f"检测龙头启动形态失败: {e}")
            return {'detected': False, 'composite_score': 0}
    
    def _detect_trend_continuation(self, data: pd.DataFrame) -> Dict[str, Any]:
        """检测趋势延续形态"""
        try:
            close = data['收盘']
            ma20 = close.rolling(20).mean()
            ma60 = close.rolling(60).mean()
            
            # 趋势方向
            trend_up = ma20.iloc[-1] > ma60.iloc[-1]
            
            # 趋势强度
            trend_strength = (close.iloc[-1] - ma20.iloc[-1]) / ma20.iloc[-1]
            
            # 调整形态
            adjustment_detected = self._detect_adjustment_pattern(data)
            
            return {
                'trend_direction': 'up' if trend_up else 'down',
                'trend_strength': abs(trend_strength),
                'adjustment_detected': adjustment_detected,
                'continuation_likely': trend_strength > 0.02 and not adjustment_detected
            }
            
        except Exception as e:
            self.logger.warning(f"检测趋势延续失败: {e}")
            return {'trend_direction': 'unknown', 'trend_strength': 0, 'continuation_likely': False}
    
    def _detect_reversal_patterns(self, data: pd.DataFrame) -> Dict[str, Any]:
        """检测反转形态"""
        try:
            close = data['收盘']
            high = data['最高']
            low = data['最低']
            
            # 简单反转检测
            recent_trend = close.iloc[-5:].mean() - close.iloc[-10:-5].mean()
            current_change = close.iloc[-1] - close.iloc[-2]
            
            reversal_detected = (recent_trend > 0 and current_change < -0.03) or (recent_trend < 0 and current_change > 0.03)
            
            return {
                'detected': reversal_detected,
                'reversal_strength': abs(current_change),
                'trend_change': current_change * recent_trend < 0
            }
            
        except Exception as e:
            self.logger.warning(f"检测反转形态失败: {e}")
            return {'detected': False, 'reversal_strength': 0}
    
    def _detect_adjustment_pattern(self, data: pd.DataFrame) -> bool:
        """检测调整形态"""
        try:
            close = data['收盘']
            # 简单调整检测：价格回撤到MA20附近
            ma20 = close.rolling(20).mean()
            adjustment = abs(close.iloc[-1] - ma20.iloc[-1]) / ma20.iloc[-1] < 0.02
            return adjustment
        except:
            return False
    
    def _is_limit_up(self, data_point) -> bool:
        """判断是否涨停"""
        try:
            code = data_point.get('代码', '000001')
            close = data_point['收盘']
            open_price = data_point['开盘']
            
            # 确定涨停阈值
            if isinstance(code, str):
                if code.startswith('68') or code.startswith('30'):  # 科创板和创业板
                    threshold = 1.20
                elif code.startswith('8') or code.startswith('4'):  # 北交所
                    threshold = 1.30
                else:  # 主板
                    threshold = 1.10
            else:
                threshold = 1.10
            
            return close >= open_price * threshold
        except:
            return False
    
    # ==================== 评分组件方法 ====================
    
    def _calculate_trend_component_score(self, trend_indicators: Dict) -> float:
        """计算趋势组件得分"""
        try:
            scores = []
            
            # 均线排列得分
            if 'ma_arrangement' in trend_indicators:
                arrangement_score = trend_indicators['ma_arrangement'].iloc[-1] if hasattr(trend_indicators['ma_arrangement'], 'iloc') else 0
                scores.append((arrangement_score + 1) / 2)  # 转换为0-1
            
            # 趋势强度得分
            if 'trend_strength' in trend_indicators:
                strength = trend_indicators['trend_strength'].iloc[-1] if hasattr(trend_indicators['trend_strength'], 'iloc') else 0
                scores.append(min(strength * 5, 1))
            
            # 趋势方向得分
            if 'trend_direction' in trend_indicators:
                direction = trend_indicators['trend_direction'].iloc[-1] if hasattr(trend_indicators['trend_direction'], 'iloc') else 0
                scores.append((direction + 1) / 2)
            
            return np.mean(scores) if scores else 0.5
            
        except Exception as e:
            self.logger.warning(f"计算趋势得分失败: {e}")
            return 0.5
    
    def _calculate_momentum_component_score(self, momentum_indicators: Dict) -> float:
        """计算动量组件得分"""
        try:
            scores = []
            
            # RSI得分
            if 'rsi' in momentum_indicators:
                rsi = momentum_indicators['rsi'].iloc[-1] if hasattr(momentum_indicators['rsi'], 'iloc') else 50
                # RSI在40-60为中性，60-80为偏强，80以上为强势
                if 60 <= rsi <= 80:
                    scores.append(0.7)
                elif rsi > 80:
                    scores.append(0.9)
                elif 40 <= rsi < 60:
                    scores.append(0.5)
                else:
                    scores.append(0.3)
            
            # MACD得分
            if 'macd' in momentum_indicators and 'macd_signal' in momentum_indicators:
                macd = momentum_indicators['macd'].iloc[-1] if hasattr(momentum_indicators['macd'], 'iloc') else 0
                signal = momentum_indicators['macd_signal'].iloc[-1] if hasattr(momentum_indicators['macd_signal'], 'iloc') else 0
                if macd > signal and macd > 0:
                    scores.append(0.8)
                elif macd > signal:
                    scores.append(0.6)
                else:
                    scores.append(0.4)
            
            return np.mean(scores) if scores else 0.5
            
        except Exception as e:
            self.logger.warning(f"计算动量得分失败: {e}")
            return 0.5
    
    def _calculate_volume_component_score(self, volume_indicators: Dict) -> float:
        """计算成交量组件得分"""
        try:
            scores = []
            
            # 量比得分
            if 'volume_ratio' in volume_indicators:
                ratio = volume_indicators['volume_ratio'].iloc[-1] if hasattr(volume_indicators['volume_ratio'], 'iloc') else 1
                if ratio > 2:
                    scores.append(0.9)
                elif ratio > 1.5:
                    scores.append(0.7)
                elif ratio > 1:
                    scores.append(0.5)
                else:
                    scores.append(0.3)
            
            # OBV趋势得分
            if 'obv' in volume_indicators:
                obv_trend = volume_indicators['obv'].iloc[-1] > volume_indicators['obv'].iloc[-5] if len(volume_indicators['obv']) > 5 else False
                scores.append(0.8 if obv_trend else 0.4)
            
            return np.mean(scores) if scores else 0.5
            
        except Exception as e:
            self.logger.warning(f"计算成交量得分失败: {e}")
            return 0.5
    
    def _calculate_volatility_component_score(self, volatility_indicators: Dict) -> float:
        """计算波动率组件得分"""
        try:
            scores = []
            
            # 布林带位置得分
            if 'bollinger_position' in volatility_indicators:
                position = volatility_indicators['bollinger_position'].iloc[-1] if hasattr(volatility_indicators['bollinger_position'], 'iloc') else 0.5
                # 在布林带中上部为佳
                if 0.5 <= position <= 0.8:
                    scores.append(0.8)
                elif position > 0.8:
                    scores.append(0.6)  # 接近上轨，可能超买
                else:
                    scores.append(0.4)
            
            # 波动率得分（适中为佳）
            if 'historical_volatility' in volatility_indicators:
                vol = volatility_indicators['historical_volatility'].iloc[-1] if hasattr(volatility_indicators['historical_volatility'], 'iloc') else 0.3
                if 0.2 <= vol <= 0.4:
                    scores.append(0.7)  # 适中波动
                elif vol < 0.2:
                    scores.append(0.5)  # 波动过低
                else:
                    scores.append(0.3)  # 波动过高
            
            return np.mean(scores) if scores else 0.5
            
        except Exception as e:
            self.logger.warning(f"计算波动率得分失败: {e}")
            return 0.5
    
    def _calculate_pattern_component_score(self, pattern_indicators: Dict) -> float:
        """计算形态组件得分"""
        try:
            scores = []
            
            # 突破形态得分
            if 'breakout' in pattern_indicators and pattern_indicators['breakout'].get('detected', False):
                scores.append(0.8)
            
            # 龙头启动形态得分
            if 'dragon_launch' in pattern_indicators:
                launch_score = pattern_indicators['dragon_launch'].get('composite_score', 0)
                scores.append(launch_score)
            
            # 连续涨停得分
            if 'limit_up_series' in pattern_indicators:
                series_strength = pattern_indicators['limit_up_series'].get('strength', 0)
                scores.append(series_strength)
            
            # 量价配合得分
            if 'volume_price_pattern' in pattern_indicators:
                if pattern_indicators['volume_price_pattern'].get('volume_price_rising', False):
                    scores.append(0.7)
                elif pattern_indicators['volume_price_pattern'].get('volume_confirmation', False):
                    scores.append(0.5)
                else:
                    scores.append(0.3)
            
            return np.mean(scores) if scores else 0.5
            
        except Exception as e:
            self.logger.warning(f"计算形态得分失败: {e}")
            return 0.5