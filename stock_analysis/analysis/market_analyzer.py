import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, Tuple, List
from datetime import datetime, timedelta
from enum import Enum
import akshare as ak

class MarketSentiment(Enum):
    """市场情绪枚举"""
    EXTREMELY_BULLISH = "极度乐观"
    BULLISH = "乐观"
    NEUTRAL = "中性"
    BEARISH = "悲观"
    EXTREMELY_BEARISH = "极度悲观"

class MarketCycle(Enum):
    """市场周期枚举"""
    BULL_MARKET = "牛市"
    BEAR_MARKET = "熊市"
    OSCILLATING_MARKET = "震荡市"
    TRANSITION_PERIOD = "转换期"
    RECOVERY_PERIOD = "修复期"

class AdvancedMarketCycleAnalyzer:
    """高级市场周期与情绪分析器 - 专为A股龙头策略优化"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # 分析参数
        self.analysis_periods = {
            'short_term': 5,
            'medium_term': 20,
            'long_term': 60
        }
        
        # 市场状态阈值
        self.thresholds = {
            'bull_market': 0.6,
            'bear_market': 0.4,
            'high_sentiment': 0.7,
            'low_sentiment': 0.3
        }
        
        # 缓存最近的市场数据
        self.market_data_cache = {}
        self.analysis_cache = {}
        self.cache_duration = 300  # 5分钟缓存
        
    def analyze_market_environment(self, market_data: pd.DataFrame, 
                                 industry_data: pd.DataFrame = None) -> Dict[str, Any]:
        """
        综合分析市场环境 - 多维度评估
        """
        try:
            if market_data is None or len(market_data) < 60:
                self.logger.warning("市场数据不足，无法进行完整分析")
                return self._get_default_analysis()
            
            # 检查缓存
            cache_key = self._generate_cache_key(market_data)
            if cache_key in self.analysis_cache:
                cache_time, cached_result = self.analysis_cache[cache_key]
                if (datetime.now() - cache_time).seconds < self.cache_duration:
                    return cached_result
            
            analysis_result = {}
            
            # 1. 市场情绪分析
            analysis_result['sentiment'] = self.analyze_market_sentiment(market_data)
            
            # 2. 市场周期判断
            analysis_result['cycle'] = self.determine_market_cycle(market_data)
            
            # 3. 技术面分析
            analysis_result['technical'] = self.analyze_technical_condition(market_data)
            
            # 4. 资金面分析
            analysis_result['capital'] = self.analyze_capital_flow(market_data)
            
            # 5. 市场热度分析
            analysis_result['heat'] = self.analyze_market_heat(market_data, industry_data)
            
            # 6. 风险偏好分析
            analysis_result['risk_appetite'] = self.analyze_risk_appetite(market_data)
            
            # 7. 综合评分
            analysis_result['composite_score'] = self._calculate_composite_score(analysis_result)
            
            # 8. 策略建议
            analysis_result['strategy_advice'] = self.get_recommended_strategy(
                analysis_result['cycle'], 
                analysis_result['sentiment']
            )
            
            # 9. 龙头策略适配
            analysis_result['dragon_strategy'] = self.get_dragon_specific_strategy(analysis_result)
            
            # 10. 市场预警
            analysis_result['warnings'] = self.generate_market_warnings(analysis_result)
            
            # 更新缓存
            self.analysis_cache[cache_key] = (datetime.now(), analysis_result)
            
            self.logger.info(f"市场环境分析完成: 周期={analysis_result['cycle'].value}, "
                           f"情绪={analysis_result['sentiment'].value}, "
                           f"评分={analysis_result['composite_score']:.2f}")
            
            return analysis_result
            
        except Exception as e:
            self.logger.error(f"市场环境分析失败: {e}")
            return self._get_default_analysis()
    
    def analyze_market_sentiment(self, market_data: pd.DataFrame) -> MarketSentiment:
        """
        分析市场情绪 - 多因子综合评估
        """
        try:
            if market_data is None or len(market_data) < 20:
                return MarketSentiment.NEUTRAL
            
            sentiment_scores = []
            
            # 1. 价格表现得分
            price_score = self._calculate_price_sentiment(market_data)
            sentiment_scores.append(price_score)
            
            # 2. 成交量情绪得分
            volume_score = self._calculate_volume_sentiment(market_data)
            sentiment_scores.append(volume_score)
            
            # 3. 波动率情绪得分
            volatility_score = self._calculate_volatility_sentiment(market_data)
            sentiment_scores.append(volatility_score)
            
            # 4. 市场宽度情绪得分
            breadth_score = self._calculate_market_breadth_sentiment(market_data)
            sentiment_scores.append(breadth_score)
            
            # 5. 技术指标情绪得分
            technical_score = self._calculate_technical_sentiment(market_data)
            sentiment_scores.append(technical_score)
            
            # 综合情绪得分
            composite_sentiment_score = np.mean(sentiment_scores)
            
            # 转换为情绪等级
            if composite_sentiment_score >= 0.8:
                return MarketSentiment.EXTREMELY_BULLISH
            elif composite_sentiment_score >= 0.6:
                return MarketSentiment.BULLISH
            elif composite_sentiment_score >= 0.4:
                return MarketSentiment.NEUTRAL
            elif composite_sentiment_score >= 0.2:
                return MarketSentiment.BEARISH
            else:
                return MarketSentiment.EXTREMELY_BEARISH
                
        except Exception as e:
            self.logger.warning(f"市场情绪分析失败: {e}")
            return MarketSentiment.NEUTRAL
    
    def determine_market_cycle(self, market_data: pd.DataFrame) -> MarketCycle:
        """
        判断市场周期 - 基于多时间框架分析
        """
        try:
            if market_data is None or len(market_data) < 60:
                return MarketCycle.OSCILLATING_MARKET
            
            cycle_scores = []
            
            # 1. 趋势分析
            trend_score = self._analyze_trend_cycle(market_data)
            cycle_scores.append(trend_score)
            
            # 2. 动量分析
            momentum_score = self._analyze_momentum_cycle(market_data)
            cycle_scores.append(momentum_score)
            
            # 3. 波动分析
            volatility_score = self._analyze_volatility_cycle(market_data)
            cycle_scores.append(volatility_score)
            
            # 4. 成交量分析
            volume_score = self._analyze_volume_cycle(market_data)
            cycle_scores.append(volume_score)
            
            # 5. 市场结构分析
            structure_score = self._analyze_market_structure(market_data)
            cycle_scores.append(structure_score)
            
            # 综合周期得分
            composite_cycle_score = np.mean(cycle_scores)
            
            # 判断市场周期
            if composite_cycle_score >= self.thresholds['bull_market']:
                return MarketCycle.BULL_MARKET
            elif composite_cycle_score <= self.thresholds['bear_market']:
                return MarketCycle.BEAR_MARKET
            elif 0.45 <= composite_cycle_score <= 0.55:
                return MarketCycle.OSCILLATING_MARKET
            elif composite_cycle_score > 0.55:
                return MarketCycle.RECOVERY_PERIOD
            else:
                return MarketCycle.TRANSITION_PERIOD
                
        except Exception as e:
            self.logger.warning(f"市场周期判断失败: {e}")
            return MarketCycle.OSCILLATING_MARKET
    
    def analyze_technical_condition(self, market_data: pd.DataFrame) -> Dict[str, Any]:
        """
        分析技术面状况
        """
        try:
            technical_condition = {}
            
            # 计算技术指标
            technical_indicators = self._calculate_technical_indicators(market_data)
            
            # 趋势分析
            technical_condition['trend'] = self._assess_trend_condition(technical_indicators)
            
            # 支撑阻力分析
            technical_condition['support_resistance'] = self._assess_support_resistance(market_data)
            
            # 关键位置分析
            technical_condition['key_levels'] = self._identify_key_levels(market_data)
            
            # 技术信号
            technical_condition['signals'] = self._generate_technical_signals(technical_indicators)
            
            # 技术评分
            technical_condition['score'] = self._calculate_technical_score(technical_condition)
            
            return technical_condition
            
        except Exception as e:
            self.logger.warning(f"技术面分析失败: {e}")
            return {'trend': 'neutral', 'score': 0.5, 'signals': []}
    
    def analyze_capital_flow(self, market_data: pd.DataFrame) -> Dict[str, Any]:
        """
        分析资金面状况
        """
        try:
            capital_flow = {}
            
            # 成交量分析
            capital_flow['volume_analysis'] = self._analyze_volume_patterns(market_data)
            
            # 资金流向分析
            capital_flow['flow_direction'] = self._analyze_capital_direction(market_data)
            
            # 增量资金分析
            capital_flow['new_capital'] = self._analyze_new_capital(market_data)
            
            # 资金情绪
            capital_flow['sentiment'] = self._assess_capital_sentiment(capital_flow)
            
            # 资金面评分
            capital_flow['score'] = self._calculate_capital_score(capital_flow)
            
            return capital_flow
            
        except Exception as e:
            self.logger.warning(f"资金面分析失败: {e}")
            return {'score': 0.5, 'sentiment': 'neutral'}
    
    def analyze_market_heat(self, market_data: pd.DataFrame, industry_data: pd.DataFrame = None) -> Dict[str, Any]:
        """
        分析市场热度
        """
        try:
            market_heat = {}
            
            # 赚钱效应分析
            market_heat['profit_effect'] = self._analyze_profit_effect(market_data)
            
            # 板块热度分析
            if industry_data is not None:
                market_heat['sector_heat'] = self._analyze_sector_heat(industry_data)
            else:
                market_heat['sector_heat'] = {'score': 0.5, 'hot_sectors': []}
            
            # 涨停板分析
            market_heat['limit_up_analysis'] = self._analyze_limit_up_heat()
            
            # 市场参与度
            market_heat['participation'] = self._analyze_market_participation(market_data)
            
            # 热度评分
            market_heat['score'] = self._calculate_heat_score(market_heat)
            
            return market_heat
            
        except Exception as e:
            self.logger.warning(f"市场热度分析失败: {e}")
            return {'score': 0.5, 'profit_effect': 'neutral'}
    
    def analyze_risk_appetite(self, market_data: pd.DataFrame) -> Dict[str, Any]:
        """
        分析市场风险偏好
        """
        try:
            risk_appetite = {}
            
            # 波动率偏好
            risk_appetite['volatility_preference'] = self._analyze_volatility_preference(market_data)
            
            # 板块偏好
            risk_appetite['sector_preference'] = self._analyze_sector_preference()
            
            # 风格偏好
            risk_appetite['style_preference'] = self._analyze_style_preference(market_data)
            
            # 风险偏好评分
            risk_appetite['score'] = self._calculate_risk_appetite_score(risk_appetite)
            
            # 偏好类型
            risk_appetite['type'] = self._classify_risk_appetite(risk_appetite['score'])
            
            return risk_appetite
            
        except Exception as e:
            self.logger.warning(f"风险偏好分析失败: {e}")
            return {'score': 0.5, 'type': 'balanced'}
    
    def get_recommended_strategy(self, market_cycle: MarketCycle, 
                               market_sentiment: MarketSentiment) -> Dict[str, Any]:
        """
        获取推荐策略 - 基于市场周期和情绪
        """
        try:
            # 基础策略框架
            base_strategies = {
                (MarketCycle.BULL_MARKET, MarketSentiment.EXTREMELY_BULLISH): {
                    'strategy': '积极进攻',
                    'position_ratio': 0.8,
                    'focus': '强势龙头，趋势龙头',
                    'stop_loss': 0.08,
                    'holding_period': '5-15天',
                    'key_points': ['追涨强势股', '关注突破机会', '适当提高仓位']
                },
                (MarketCycle.BULL_MARKET, MarketSentiment.BULLISH): {
                    'strategy': '稳健进攻',
                    'position_ratio': 0.7,
                    'focus': '趋势龙头，中军龙头',
                    'stop_loss': 0.07,
                    'holding_period': '5-10天',
                    'key_points': ['关注回调买入', '均衡配置', '控制单票仓位']
                },
                (MarketCycle.OSCILLATING_MARKET, MarketSentiment.NEUTRAL): {
                    'strategy': '震荡策略',
                    'position_ratio': 0.5,
                    'focus': '日内龙头，中军龙头',
                    'stop_loss': 0.06,
                    'holding_period': '3-7天',
                    'key_points': ['高抛低吸', '快进快出', '严格止损']
                },
                (MarketCycle.BEAR_MARKET, MarketSentiment.BEARISH): {
                    'strategy': '防御策略',
                    'position_ratio': 0.3,
                    'focus': '中军龙头，超跌反弹',
                    'stop_loss': 0.05,
                    'holding_period': '1-5天',
                    'key_points': ['轻仓操作', '关注反弹', '严格风控']
                },
                (MarketCycle.BEAR_MARKET, MarketSentiment.EXTREMELY_BEARISH): {
                    'strategy': '空仓观望',
                    'position_ratio': 0.1,
                    'focus': '无',
                    'stop_loss': 0.03,
                    'holding_period': '1-3天',
                    'key_points': ['保持现金', '等待信号', '避免抄底']
                }
            }
            
            # 查找匹配策略
            strategy_key = (market_cycle, market_sentiment)
            if strategy_key in base_strategies:
                return base_strategies[strategy_key]
            else:
                # 默认策略
                return {
                    'strategy': '谨慎操作',
                    'position_ratio': 0.4,
                    'focus': '中军龙头',
                    'stop_loss': 0.06,
                    'holding_period': '3-7天',
                    'key_points': ['控制仓位', '关注风险', '灵活调整']
                }
                
        except Exception as e:
            self.logger.warning(f"策略推荐失败: {e}")
            return self._get_default_strategy()
    
    def get_dragon_specific_strategy(self, market_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """
        获取龙头股特定策略
        """
        try:
            market_cycle = market_analysis['cycle']
            market_sentiment = market_analysis['sentiment']
            technical_score = market_analysis['technical']['score']
            capital_score = market_analysis['capital']['score']
            
            dragon_strategy = {}
            
            # 不同类型龙头的适应性
            dragon_adaptability = {
                'space_dragon': self._assess_space_dragon_adaptability(market_cycle, market_sentiment, technical_score),
                'intraday_dragon': self._assess_intraday_dragon_adaptability(market_cycle, market_sentiment, capital_score),
                'steady_dragon': self._assess_steady_dragon_adaptability(market_cycle, market_sentiment, technical_score),
                'trend_dragon': self._assess_trend_dragon_adaptability(market_cycle, market_sentiment, technical_score)
            }
            
            # 推荐龙头类型
            recommended_types = [dragon_type for dragon_type, adapt_score in dragon_adaptability.items() 
                               if adapt_score > 0.6]
            
            # 策略建议
            dragon_strategy['recommended_types'] = recommended_types
            dragon_strategy['adaptability_scores'] = dragon_adaptability
            dragon_strategy['focus_suggestions'] = self._generate_dragon_focus_suggestions(dragon_adaptability)
            dragon_strategy['risk_adjustments'] = self._calculate_dragon_risk_adjustments(market_analysis)
            
            return dragon_strategy
            
        except Exception as e:
            self.logger.warning(f"龙头策略生成失败: {e}")
            return {'recommended_types': ['steady_dragon'], 'adaptability_scores': {}}
    
    def generate_market_warnings(self, market_analysis: Dict[str, Any]) -> List[str]:
        """
        生成市场预警
        """
        warnings = []
        
        try:
            # 技术面预警
            technical_warnings = self._generate_technical_warnings(market_analysis['technical'])
            warnings.extend(technical_warnings)
            
            # 资金面预警
            capital_warnings = self._generate_capital_warnings(market_analysis['capital'])
            warnings.extend(capital_warnings)
            
            # 情绪面预警
            sentiment_warnings = self._generate_sentiment_warnings(market_analysis['sentiment'])
            warnings.extend(sentiment_warnings)
            
            # 周期预警
            cycle_warnings = self._generate_cycle_warnings(market_analysis['cycle'])
            warnings.extend(cycle_warnings)
            
            return warnings
            
        except Exception as e:
            self.logger.warning(f"预警生成失败: {e}")
            return ["市场分析数据不全，请谨慎操作"]
    
    # ==================== 核心分析方法 ====================
    
    def _calculate_price_sentiment(self, market_data: pd.DataFrame) -> float:
        """计算价格情绪得分"""
        try:
            close_prices = market_data['收盘']
            
            # 短期表现
            short_term_return = (close_prices.iloc[-1] / close_prices.iloc[-5] - 1) * 100
            
            # 中期表现
            medium_term_return = (close_prices.iloc[-1] / close_prices.iloc[-20] - 1) * 100
            
            # 趋势强度
            ma20 = close_prices.rolling(20).mean()
            trend_strength = (close_prices.iloc[-1] / ma20.iloc[-1] - 1) * 100
            
            # 综合价格情绪得分
            price_score = (
                min(max(short_term_return / 5 + 0.5, 0), 1) * 0.4 +
                min(max(medium_term_return / 10 + 0.5, 0), 1) * 0.4 +
                min(max(trend_strength / 5 + 0.5, 0), 1) * 0.2
            )
            
            return price_score
            
        except Exception as e:
            self.logger.debug(f"价格情绪计算失败: {e}")
            return 0.5
    
    def _calculate_volume_sentiment(self, market_data: pd.DataFrame) -> float:
        """计算成交量情绪得分"""
        try:
            volume = market_data['成交量']
            
            # 量比分析
            volume_ma5 = volume.rolling(5).mean()
            volume_ratio = volume.iloc[-1] / volume_ma5.iloc[-1] if volume_ma5.iloc[-1] > 0 else 1
            
            # 量价配合
            price_change = (market_data['收盘'].iloc[-1] / market_data['收盘'].iloc[-2] - 1) * 100
            volume_change = (volume.iloc[-1] / volume.iloc[-2] - 1) * 100
            
            volume_price_match = 1 if (price_change > 0 and volume_change > 0) or (price_change < 0 and volume_change < 0) else 0.5
            
            # 成交量情绪得分
            volume_score = (
                min(volume_ratio / 2, 1) * 0.6 +
                volume_price_match * 0.4
            )
            
            return volume_score
            
        except Exception as e:
            self.logger.debug(f"成交量情绪计算失败: {e}")
            return 0.5
    
    def _calculate_volatility_sentiment(self, market_data: pd.DataFrame) -> float:
        """计算波动率情绪得分"""
        try:
            close_prices = market_data['收盘']
            high_prices = market_data['最高']
            low_prices = market_data['最低']
            
            # 历史波动率
            returns = close_prices.pct_change().dropna()
            historical_volatility = returns.std() * np.sqrt(252)
            
            # ATR波动率
            atr = self._calculate_atr(high_prices, low_prices, close_prices)
            atr_percent = atr.iloc[-1] / close_prices.iloc[-1]
            
            # 波动率情绪（低波动通常对应谨慎情绪，高波动对应恐慌或贪婪）
            if historical_volatility < 0.2:
                volatility_score = 0.3  # 低波动，市场谨慎
            elif historical_volatility < 0.4:
                volatility_score = 0.6  # 适中波动，健康市场
            else:
                volatility_score = 0.2  # 高波动，市场恐慌或过度投机
            
            return volatility_score
            
        except Exception as e:
            self.logger.debug(f"波动率情绪计算失败: {e}")
            return 0.5
    
    def _calculate_market_breadth_sentiment(self, market_data: pd.DataFrame) -> float:
        """计算市场宽度情绪得分"""
        try:
            # 这里简化处理，实际应该获取全市场数据
            # 使用涨跌家数比作为代理
            advance_ratio = 0.5  # 默认值
            
            # 尝试获取市场宽度数据
            try:
                market_breadth = ak.stock_sz_a_spot_em()
                if market_breadth is not None and not market_breadth.empty:
                    if '涨跌幅' in market_breadth.columns:
                        advances = (market_breadth['涨跌幅'] > 0).sum()
                        declines = (market_breadth['涨跌幅'] < 0).sum()
                        total = len(market_breadth)
                        if total > 0:
                            advance_ratio = advances / total
            except:
                pass
            
            # 市场宽度情绪得分
            breadth_score = advance_ratio
            
            return breadth_score
            
        except Exception as e:
            self.logger.debug(f"市场宽度情绪计算失败: {e}")
            return 0.5
    
    def _calculate_technical_sentiment(self, market_data: pd.DataFrame) -> float:
        """计算技术指标情绪得分"""
        try:
            close_prices = market_data['收盘']
            
            # RSI情绪
            rsi = self._calculate_rsi(close_prices)
            rsi_value = rsi.iloc[-1] if len(rsi) > 0 else 50
            
            # MACD情绪
            macd, signal, _ = self._calculate_macd(close_prices)
            macd_value = macd.iloc[-1] if len(macd) > 0 else 0
            signal_value = signal.iloc[-1] if len(signal) > 0 else 0
            
            # 技术指标情绪得分
            rsi_score = min(max((rsi_value - 30) / 40, 0), 1)  # RSI在30-70间为正常
            macd_score = 1 if macd_value > signal_value else 0.5
            
            technical_score = (rsi_score * 0.6 + macd_score * 0.4)
            
            return technical_score
            
        except Exception as e:
            self.logger.debug(f"技术指标情绪计算失败: {e}")
            return 0.5
    
    def _analyze_trend_cycle(self, market_data: pd.DataFrame) -> float:
        """分析趋势周期"""
        try:
            close_prices = market_data['收盘']
            
            # 多时间框架趋势分析
            ma20 = close_prices.rolling(20).mean()
            ma60 = close_prices.rolling(60).mean()
            
            # 短期趋势
            short_trend = 1 if close_prices.iloc[-1] > ma20.iloc[-1] else 0
            
            # 中期趋势
            medium_trend = 1 if ma20.iloc[-1] > ma60.iloc[-1] else 0
            
            # 趋势强度
            trend_strength = (close_prices.iloc[-1] / ma60.iloc[-1] - 1) * 100
            
            # 趋势周期得分
            trend_score = (short_trend * 0.4 + medium_trend * 0.6 + min(max(trend_strength / 20 + 0.5, 0), 1) * 0.2) / 1.2
            
            return trend_score
            
        except Exception as e:
            self.logger.debug(f"趋势周期分析失败: {e}")
            return 0.5
    
    def _analyze_momentum_cycle(self, market_data: pd.DataFrame) -> float:
        """分析动量周期"""
        try:
            close_prices = market_data['收盘']
            
            # 动量指标
            momentum_5 = (close_prices.iloc[-1] / close_prices.iloc[-5] - 1) * 100
            momentum_20 = (close_prices.iloc[-1] / close_prices.iloc[-20] - 1) * 100
            
            # 动量加速度
            momentum_accel = momentum_5 - momentum_20
            
            # 动量周期得分
            momentum_score = (
                min(max(momentum_5 / 10 + 0.5, 0), 1) * 0.4 +
                min(max(momentum_20 / 20 + 0.5, 0), 1) * 0.4 +
                min(max(momentum_accel / 5 + 0.5, 0), 1) * 0.2
            )
            
            return momentum_score
            
        except Exception as e:
            self.logger.debug(f"动量周期分析失败: {e}")
            return 0.5
    
    def _analyze_volatility_cycle(self, market_data: pd.DataFrame) -> float:
        """分析波动周期"""
        try:
            close_prices = market_data['收盘']
            
            # 波动率分析
            returns = close_prices.pct_change().dropna()
            volatility = returns.std() * np.sqrt(252)
            
            # 波动率周期（中等波动率对应健康市场）
            if volatility < 0.15:
                volatility_score = 0.3  # 低波动，市场冷淡
            elif volatility < 0.35:
                volatility_score = 0.7  # 适中波动，健康市场
            else:
                volatility_score = 0.4  # 高波动，市场不稳定
            
            return volatility_score
            
        except Exception as e:
            self.logger.debug(f"波动周期分析失败: {e}")
            return 0.5
    
    def _analyze_volume_cycle(self, market_data: pd.DataFrame) -> float:
        """分析成交量周期"""
        try:
            volume = market_data['成交量']
            
            # 成交量趋势
            volume_ma20 = volume.rolling(20).mean()
            volume_trend = volume.iloc[-1] / volume_ma20.iloc[-1] if volume_ma20.iloc[-1] > 0 else 1
            
            # 成交量周期得分
            if volume_trend < 0.8:
                volume_score = 0.3  # 缩量
            elif volume_trend < 1.2:
                volume_score = 0.6  # 平量
            else:
                volume_score = 0.8  # 放量
            
            return volume_score
            
        except Exception as e:
            self.logger.debug(f"成交量周期分析失败: {e}")
            return 0.5
    
    def _analyze_market_structure(self, market_data: pd.DataFrame) -> float:
        """分析市场结构"""
        try:
            close_prices = market_data['收盘']
            high_prices = market_data['最高']
            low_prices = market_data['最低']
            
            # 高低点分析
            recent_high = high_prices.iloc[-20:].max()
            recent_low = low_prices.iloc[-20:].min()
            current_price = close_prices.iloc[-1]
            
            # 位置分析
            position_ratio = (current_price - recent_low) / (recent_high - recent_low) if (recent_high - recent_low) > 0 else 0.5
            
            # 市场结构得分
            structure_score = position_ratio
            
            return structure_score
            
        except Exception as e:
            self.logger.debug(f"市场结构分析失败: {e}")
            return 0.5
    
    # ==================== 技术指标计算方法 ====================
    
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
    
    def _calculate_atr(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """计算ATR"""
        high_low = high - low
        high_close = np.abs(high - close.shift())
        low_close = np.abs(low - close.shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        atr = true_range.rolling(period).mean()
        return atr
    
    # ==================== 策略适配方法 ====================
    
    def _assess_space_dragon_adaptability(self, market_cycle: MarketCycle, 
                                        market_sentiment: MarketSentiment, 
                                        technical_score: float) -> float:
        """评估空间龙适应性"""
        adaptability = 0.5
        
        # 市场周期影响
        if market_cycle == MarketCycle.BULL_MARKET:
            adaptability += 0.3
        elif market_cycle == MarketCycle.BEAR_MARKET:
            adaptability -= 0.3
        
        # 市场情绪影响
        if market_sentiment in [MarketSentiment.BULLISH, MarketSentiment.EXTREMELY_BULLISH]:
            adaptability += 0.2
        elif market_sentiment in [MarketSentiment.BEARISH, MarketSentiment.EXTREMELY_BEARISH]:
            adaptability -= 0.2
        
        # 技术面影响
        adaptability += (technical_score - 0.5) * 0.2
        
        return max(0, min(1, adaptability))
    
    def _assess_intraday_dragon_adaptability(self, market_cycle: MarketCycle,
                                           market_sentiment: MarketSentiment,
                                           capital_score: float) -> float:
        """评估日内龙适应性"""
        adaptability = 0.5
        
        # 市场周期影响（震荡市最适合）
        if market_cycle == MarketCycle.OSCILLATING_MARKET:
            adaptability += 0.3
        elif market_cycle == MarketCycle.BULL_MARKET:
            adaptability += 0.1
        else:
            adaptability -= 0.2
        
        # 市场情绪影响（中性情绪最适合）
        if market_sentiment == MarketSentiment.NEUTRAL:
            adaptability += 0.2
        elif market_sentiment in [MarketSentiment.EXTREMELY_BULLISH, MarketSentiment.EXTREMELY_BEARISH]:
            adaptability -= 0.2
        
        # 资金面影响
        adaptability += (capital_score - 0.5) * 0.3
        
        return max(0, min(1, adaptability))
    
    def _assess_steady_dragon_adaptability(self, market_cycle: MarketCycle,
                                         market_sentiment: MarketSentiment,
                                         technical_score: float) -> float:
        """评估中军龙适应性"""
        adaptability = 0.7  # 中军龙适应性较强
        
        # 市场周期影响（熊市中最适合）
        if market_cycle == MarketCycle.BEAR_MARKET:
            adaptability += 0.2
        elif market_cycle == MarketCycle.BULL_MARKET:
            adaptability += 0.1
        
        # 市场情绪影响
        if market_sentiment in [MarketSentiment.BEARISH, MarketSentiment.EXTREMELY_BEARISH]:
            adaptability += 0.1
        
        # 技术面影响
        adaptability += (technical_score - 0.5) * 0.1
        
        return max(0, min(1, adaptability))
    
    def _assess_trend_dragon_adaptability(self, market_cycle: MarketCycle,
                                        market_sentiment: MarketSentiment,
                                        technical_score: float) -> float:
        """评估趋势龙适应性"""
        adaptability = 0.5
        
        # 市场周期影响（牛市中最适合）
        if market_cycle == MarketCycle.BULL_MARKET:
            adaptability += 0.3
        elif market_cycle == MarketCycle.BEAR_MARKET:
            adaptability -= 0.3
        
        # 市场情绪影响
        if market_sentiment in [MarketSentiment.BULLISH, MarketSentiment.EXTREMELY_BULLISH]:
            adaptability += 0.2
        elif market_sentiment in [MarketSentiment.BEARISH, MarketSentiment.EXTREMELY_BEARISH]:
            adaptability -= 0.2
        
        # 技术面影响
        adaptability += (technical_score - 0.5) * 0.3
        
        return max(0, min(1, adaptability))
    
    def _generate_dragon_focus_suggestions(self, adaptability_scores: Dict[str, float]) -> List[str]:
        """生成龙头关注建议"""
        suggestions = []
        
        # 找出最适合的龙头类型
        best_adapted = max(adaptability_scores.items(), key=lambda x: x[1])
        
        if best_adapted[1] > 0.7:
            dragon_type = best_adapted[0]
            if dragon_type == 'space_dragon':
                suggestions.append("重点关注空间龙，适合追涨强势股")
            elif dragon_type == 'intraday_dragon':
                suggestions.append("重点关注日内龙，适合短线操作")
            elif dragon_type == 'steady_dragon':
                suggestions.append("重点关注中军龙，适合稳健投资")
            elif dragon_type == 'trend_dragon':
                suggestions.append("重点关注趋势龙，适合趋势跟踪")
        
        # 根据适应性评分给出建议
        for dragon_type, score in adaptability_scores.items():
            if score < 0.3:
                if dragon_type == 'space_dragon':
                    suggestions.append("当前环境不适合空间龙，避免追高")
                elif dragon_type == 'intraday_dragon':
                    suggestions.append("当前环境不适合日内龙，减少短线操作")
        
        return suggestions
    
    def _calculate_dragon_risk_adjustments(self, market_analysis: Dict[str, Any]) -> Dict[str, float]:
        """计算龙头风险调整"""
        adjustments = {}
        
        # 基于市场环境调整风险参数
        market_cycle = market_analysis['cycle']
        market_sentiment = market_analysis['sentiment']
        composite_score = market_analysis['composite_score']
        
        # 风险调整因子
        if market_cycle == MarketCycle.BULL_MARKET and market_sentiment in [MarketSentiment.BULLISH, MarketSentiment.EXTREMELY_BULLISH]:
            risk_adjustment = 1.2
        elif market_cycle == MarketCycle.BEAR_MARKET or market_sentiment in [MarketSentiment.BEARISH, MarketSentiment.EXTREMELY_BEARISH]:
            risk_adjustment = 0.6
        else:
            risk_adjustment = 1.0
        
        adjustments['position_multiplier'] = risk_adjustment
        adjustments['stop_loss_multiplier'] = 2.0 - risk_adjustment  # 风险高时止损紧
        
        return adjustments
    
    # ==================== 辅助方法 ====================
    
    def _calculate_composite_score(self, analysis_result: Dict[str, Any]) -> float:
        """计算综合评分"""
        try:
            weights = {
                'sentiment': 0.25,
                'cycle': 0.20,
                'technical': 0.20,
                'capital': 0.15,
                'heat': 0.10,
                'risk_appetite': 0.10
            }
            
            # 转换枚举值为数值
            sentiment_score = self._sentiment_to_score(analysis_result['sentiment'])
            cycle_score = self._cycle_to_score(analysis_result['cycle'])
            
            scores = {
                'sentiment': sentiment_score,
                'cycle': cycle_score,
                'technical': analysis_result['technical']['score'],
                'capital': analysis_result['capital']['score'],
                'heat': analysis_result['heat']['score'],
                'risk_appetite': analysis_result['risk_appetite']['score']
            }
            
            composite_score = sum(scores[key] * weights[key] for key in weights)
            
            return composite_score
            
        except Exception as e:
            self.logger.warning(f"综合评分计算失败: {e}")
            return 0.5
    
    def _sentiment_to_score(self, sentiment: MarketSentiment) -> float:
        """情绪枚举转数值"""
        mapping = {
            MarketSentiment.EXTREMELY_BULLISH: 0.9,
            MarketSentiment.BULLISH: 0.7,
            MarketSentiment.NEUTRAL: 0.5,
            MarketSentiment.BEARISH: 0.3,
            MarketSentiment.EXTREMELY_BEARISH: 0.1
        }
        return mapping.get(sentiment, 0.5)
    
    def _cycle_to_score(self, cycle: MarketCycle) -> float:
        """周期枚举转数值"""
        mapping = {
            MarketCycle.BULL_MARKET: 0.8,
            MarketCycle.RECOVERY_PERIOD: 0.7,
            MarketCycle.OSCILLATING_MARKET: 0.5,
            MarketCycle.TRANSITION_PERIOD: 0.4,
            MarketCycle.BEAR_MARKET: 0.2
        }
        return mapping.get(cycle, 0.5)
    
    def _generate_cache_key(self, market_data: pd.DataFrame) -> str:
        """生成缓存键"""
        if market_data is None or len(market_data) == 0:
            return "default"
        
        latest_date = market_data.index[-1] if hasattr(market_data.index, '__len__') else "unknown"
        data_hash = hash(str(market_data.iloc[-10:].values.tobytes()))
        
        return f"market_analysis_{latest_date}_{data_hash}"
    
    def _get_default_analysis(self) -> Dict[str, Any]:
        """获取默认分析结果"""
        return {
            'sentiment': MarketSentiment.NEUTRAL,
            'cycle': MarketCycle.OSCILLATING_MARKET,
            'technical': {'score': 0.5},
            'capital': {'score': 0.5},
            'heat': {'score': 0.5},
            'risk_appetite': {'score': 0.5},
            'composite_score': 0.5,
            'strategy_advice': self._get_default_strategy(),
            'dragon_strategy': {'recommended_types': ['steady_dragon']},
            'warnings': ['市场数据不足，请谨慎操作']
        }
    
    def _get_default_strategy(self) -> Dict[str, Any]:
        """获取默认策略"""
        return {
            'strategy': '谨慎操作',
            'position_ratio': 0.4,
            'focus': '中军龙头',
            'stop_loss': 0.06,
            'holding_period': '3-7天',
            'key_points': ['控制仓位', '关注风险', '灵活调整']
        }
    
    # ==================== 简化实现的方法（实际应该完整实现） ====================
    
    def _assess_trend_condition(self, technical_indicators: Dict) -> str:
        """评估趋势状况"""
        return "neutral"
    
    def _assess_support_resistance(self, market_data: pd.DataFrame) -> Dict[str, float]:
        """评估支撑阻力"""
        return {'support': 0, 'resistance': 0}
    
    def _identify_key_levels(self, market_data: pd.DataFrame) -> List[float]:
        """识别关键位置"""
        return []
    
    def _generate_technical_signals(self, technical_indicators: Dict) -> List[str]:
        """生成技术信号"""
        return []
    
    def _calculate_technical_score(self, technical_condition: Dict) -> float:
        """计算技术评分"""
        return 0.5
    
    def _analyze_volume_patterns(self, market_data: pd.DataFrame) -> Dict[str, Any]:
        """分析成交量模式"""
        return {}
    
    def _analyze_capital_direction(self, market_data: pd.DataFrame) -> str:
        """分析资金方向"""
        return "neutral"
    
    def _analyze_new_capital(self, market_data: pd.DataFrame) -> bool:
        """分析增量资金"""
        return False
    
    def _assess_capital_sentiment(self, capital_flow: Dict) -> str:
        """评估资金情绪"""
        return "neutral"
    
    def _calculate_capital_score(self, capital_flow: Dict) -> float:
        """计算资金面评分"""
        return 0.5
    
    def _analyze_profit_effect(self, market_data: pd.DataFrame) -> str:
        """分析赚钱效应"""
        return "neutral"
    
    def _analyze_sector_heat(self, industry_data: pd.DataFrame) -> Dict[str, Any]:
        """分析板块热度"""
        return {'score': 0.5, 'hot_sectors': []}
    
    def _analyze_limit_up_heat(self) -> Dict[str, Any]:
        """分析涨停板热度"""
        return {'count': 0, 'score': 0.5}
    
    def _analyze_market_participation(self, market_data: pd.DataFrame) -> float:
        """分析市场参与度"""
        return 0.5
    
    def _calculate_heat_score(self, market_heat: Dict) -> float:
        """计算热度评分"""
        return 0.5
    
    def _analyze_volatility_preference(self, market_data: pd.DataFrame) -> str:
        """分析波动率偏好"""
        return "neutral"
    
    def _analyze_sector_preference(self) -> str:
        """分析板块偏好"""
        return "balanced"
    
    def _analyze_style_preference(self, market_data: pd.DataFrame) -> str:
        """分析风格偏好"""
        return "balanced"
    
    def _calculate_risk_appetite_score(self, risk_appetite: Dict) -> float:
        """计算风险偏好评分"""
        return 0.5
    
    def _classify_risk_appetite(self, score: float) -> str:
        """分类风险偏好"""
        return "balanced"
    
    def _generate_technical_warnings(self, technical_condition: Dict) -> List[str]:
        """生成技术面预警"""
        return []
    
    def _generate_capital_warnings(self, capital_flow: Dict) -> List[str]:
        """生成资金面预警"""
        return []
    
    def _generate_sentiment_warnings(self, market_sentiment: MarketSentiment) -> List[str]:
        """生成情绪面预警"""
        return []
    
    def _generate_cycle_warnings(self, market_cycle: MarketCycle) -> List[str]:
        """生成周期预警"""
        return []

# 保持原有类名兼容性
class MarketCycleAnalyzer(AdvancedMarketCycleAnalyzer):
    """兼容原有类名"""
    pass