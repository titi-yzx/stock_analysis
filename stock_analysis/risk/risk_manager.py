import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Tuple
from enum import Enum

class RiskLevel(Enum):
    """风险等级枚举"""
    VERY_LOW = 0.2
    LOW = 0.4
    MEDIUM = 0.6
    HIGH = 0.8
    VERY_HIGH = 1.0

class MarketRegime(Enum):
    """市场状态枚举"""
    BULL = "bull"          # 牛市
    BEAR = "bear"          # 熊市
    OSCILLATING = "oscillating"  # 震荡市
    TRANSITION = "transition"    # 转换期

class AdvancedRiskManagementSystem:
    """专业风险控制系统 - 专为龙头股交易优化"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # 风险参数
        self.max_position_per_stock = self.config.get('risk_management.max_position_per_stock', 0.2)
        self.max_drawdown_limit = self.config.get('risk_management.max_drawdown_limit', -0.08)
        self.volatility_filter = self.config.get('risk_management.volatility_filter', 0.05)
        self.stop_loss_days = self.config.get('risk_management.stop_loss_days', 5)
        self.sentiment_multipliers = self.config.get('risk_management.sentiment_multipliers', {})
        
        # 动态风险参数
        self.current_market_regime = MarketRegime.OSCILLATING
        self.overall_market_risk = 0.5  # 0-1, 1表示最高风险
        self.portfolio_risk_exposure = 0.0
        
        # 风险监控
        self.risk_metrics_history = []
        self.max_portfolio_drawdown = 0.0
        self.consecutive_losses = 0
        
        # 龙头股特有风险参数
        self.dragon_specific_params = {
            'space_dragon': {'max_position': 0.15, 'stop_loss': 0.10, 'volatility_tolerance': 0.08},
            'intraday_dragon': {'max_position': 0.12, 'stop_loss': 0.08, 'volatility_tolerance': 0.06},
            'steady_dragon': {'max_position': 0.20, 'stop_loss': 0.06, 'volatility_tolerance': 0.04},
            'trend_dragon': {'max_position': 0.18, 'stop_loss': 0.07, 'volatility_tolerance': 0.05}
        }
    
    def calculate_position_size(self, dragon_score: float, dragon_type: str = 'unknown', 
                              current_drawdown: float = 0.0, portfolio_value: float = 100000,
                              market_sentiment: str = 'neutral', volatility: float = 0.05) -> Dict[str, float]:
        """
        计算仓位大小 - 多维度风险评估 (修复版本，提供默认参数)
        """
        try:
            # 基础风险检查
            if current_drawdown < self.max_drawdown_limit:
                return {'position_value': 0, 'shares': 0, 'reason': '触发最大回撤止损'}
            
            if volatility > self.volatility_filter * 2:
                return {'position_value': 0, 'shares': 0, 'reason': '波动率过高'}
            
            # 获取龙头类型特定参数
            dragon_params = self.dragon_specific_params.get(dragon_type, 
                                                          {'max_position': 0.15, 'stop_loss': 0.08, 'volatility_tolerance': 0.06})
            
            # 基础仓位计算
            base_position_ratio = min(dragon_params['max_position'], 
                                    dragon_score * dragon_params['max_position'])
            
            # 波动率调整
            volatility_adjustment = self._calculate_volatility_adjustment(volatility, dragon_params['volatility_tolerance'])
            
            # 市场情绪调整
            sentiment_adjustment = self.get_sentiment_multiplier(market_sentiment)
            
            # 市场状态调整
            regime_adjustment = self._get_market_regime_adjustment()
            
            # 连败调整
            loss_adjustment = self._calculate_loss_adjustment()
            
            # 组合风险调整
            portfolio_adjustment = self._calculate_portfolio_adjustment()
            
            # 最终仓位比例
            final_position_ratio = (base_position_ratio * volatility_adjustment * 
                                  sentiment_adjustment * regime_adjustment * 
                                  loss_adjustment * portfolio_adjustment)
            
            # 确保在合理范围内
            final_position_ratio = max(0.02, min(final_position_ratio, dragon_params['max_position']))
            
            # 计算具体金额和股数
            position_value = portfolio_value * final_position_ratio
            
            result = {
                'position_value': position_value,
                'position_ratio': final_position_ratio,
                'shares': 0,  # 需要价格信息才能计算
                'max_loss': position_value * dragon_params['stop_loss'],
                'risk_level': self._assess_risk_level(final_position_ratio, volatility, dragon_type),
                'adjustment_factors': {
                    'volatility': volatility_adjustment,
                    'sentiment': sentiment_adjustment,
                    'regime': regime_adjustment,
                    'loss': loss_adjustment,
                    'portfolio': portfolio_adjustment
                }
            }
            
            self.logger.info(f"仓位计算: 类型={dragon_type}, 得分={dragon_score:.2f}, "
                           f"仓位比例={final_position_ratio:.2%}, 金额={position_value:.0f}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"仓位计算失败: {e}")
            return {'position_value': 0, 'shares': 0, 'reason': f'计算错误: {str(e)}'}
    
    def should_stop_loss(self, position_data: Dict[str, Any], current_price: float, 
                        current_volatility: float, market_condition: str) -> Dict[str, Any]:
        """
        动态止损判断 - 多条件触发
        """
        try:
            entry_price = position_data['entry_price']
            entry_date = position_data['entry_date']
            dragon_type = position_data.get('dragon_type', 'unknown')
            position_size = position_data['position_size']
            current_pnl = position_data.get('current_pnl', 0)
            
            stop_conditions = {}
            
            # 1. 最大回撤止损
            current_drawdown = (current_price - entry_price) / entry_price
            max_drawdown_stop = current_drawdown < -self._get_dragon_stop_loss(dragon_type)
            stop_conditions['max_drawdown'] = max_drawdown_stop
            
            # 2. 波动率止损
            volatility_stop = current_volatility > self.volatility_filter * 3
            stop_conditions['volatility'] = volatility_stop
            
            # 3. 时间止损
            time_stop = self._check_time_stop(entry_date)
            stop_conditions['time'] = time_stop
            
            # 4. 技术面止损
            technical_stop = self._check_technical_stop(position_data, current_price)
            stop_conditions['technical'] = technical_stop
            
            # 5. 市场环境止损
            market_stop = self._check_market_condition_stop(market_condition, dragon_type)
            stop_conditions['market'] = market_stop
            
            # 6. 盈利保护止损
            profit_protection_stop = self._check_profit_protection(current_pnl, position_size)
            stop_conditions['profit_protection'] = profit_protection_stop
            
            # 综合判断
            should_stop = (max_drawdown_stop or volatility_stop or time_stop or 
                          technical_stop or market_stop or profit_protection_stop)
            
            result = {
                'should_stop': should_stop,
                'conditions': stop_conditions,
                'current_drawdown': current_drawdown,
                'stop_reasons': [key for key, value in stop_conditions.items() if value]
            }
            
            if should_stop:
                self.logger.warning(f"触发止损条件: {result['stop_reasons']}, "
                                  f"回撤: {current_drawdown:.2%}")
                self.consecutive_losses += 1
            
            return result
            
        except Exception as e:
            self.logger.error(f"止损判断失败: {e}")
            return {'should_stop': False, 'conditions': {}, 'stop_reasons': []}
    
    def calculate_take_profit(self, position_data: Dict[str, Any], current_price: float,
                            market_sentiment: str, dragon_type: str) -> Dict[str, float]:
        """
        计算止盈目标 - 动态调整
        """
        try:
            entry_price = position_data['entry_price']
            dragon_score = position_data.get('dragon_score', 0.5)
            volatility = position_data.get('volatility', 0.05)
            
            # 基础止盈比例
            base_take_profit = self._get_base_take_profit(dragon_type)
            
            # 得分调整
            score_adjustment = 1 + (dragon_score - 0.5) * 0.5
            
            # 波动率调整
            volatility_adjustment = 1 + min(volatility / 0.05, 1) * 0.3
            
            # 市场情绪调整
            sentiment_adjustment = self.get_sentiment_multiplier(market_sentiment)
            
            # 最终止盈比例
            final_take_profit_ratio = base_take_profit * score_adjustment * volatility_adjustment * sentiment_adjustment
            
            # 计算具体价格目标
            take_profit_price = entry_price * (1 + final_take_profit_ratio)
            
            # 分档止盈目标
            targets = {
                'target_1': entry_price * (1 + final_take_profit_ratio * 0.5),
                'target_2': entry_price * (1 + final_take_profit_ratio * 0.8),
                'target_3': take_profit_price,
                'aggressive_target': entry_price * (1 + final_take_profit_ratio * 1.2)
            }
            
            result = {
                'primary_target': take_profit_price,
                'targets': targets,
                'profit_ratio': final_take_profit_ratio,
                'adjustment_factors': {
                    'score': score_adjustment,
                    'volatility': volatility_adjustment,
                    'sentiment': sentiment_adjustment
                }
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"止盈计算失败: {e}")
            return {'primary_target': 0, 'targets': {}, 'profit_ratio': 0}
    
    def update_market_regime(self, market_data: pd.DataFrame, technical_indicators: Dict[str, Any]) -> MarketRegime:
        """
        更新市场状态判断
        """
        try:
            if market_data is None or len(market_data) < 50:
                return self.current_market_regime
            
            # 计算市场状态指标
            regime_score = self._calculate_market_regime_score(market_data, technical_indicators)
            
            # 判断市场状态
            if regime_score > 0.7:
                new_regime = MarketRegime.BULL
            elif regime_score < 0.3:
                new_regime = MarketRegime.BEAR
            elif 0.4 <= regime_score <= 0.6:
                new_regime = MarketRegime.OSCILLATING
            else:
                new_regime = MarketRegime.TRANSITION
            
            if new_regime != self.current_market_regime:
                self.logger.info(f"市场状态变化: {self.current_market_regime.value} -> {new_regime.value}")
                self.current_market_regime = new_regime
            
            # 更新整体市场风险
            self.overall_market_risk = self._calculate_overall_market_risk(market_data, technical_indicators)
            
            return self.current_market_regime
            
        except Exception as e:
            self.logger.error(f"更新市场状态失败: {e}")
            return self.current_market_regime
    
    def get_trading_advice(self, dragon_type: str, market_regime: MarketRegime, 
                          market_sentiment: str) -> Dict[str, Any]:
        """
        获取交易建议 - 基于市场环境和龙头类型
        """
        try:
            base_strategy = self._get_base_strategy(market_regime)
            
            # 根据龙头类型调整
            dragon_adjustments = self._get_dragon_type_adjustments(dragon_type)
            
            # 根据市场情绪调整
            sentiment_multiplier = self.get_sentiment_multiplier(market_sentiment)
            
            # 综合建议
            advice = {
                'suggested_position_ratio': base_strategy['position_ratio'] * dragon_adjustments['position_multiplier'] * sentiment_multiplier,
                'stop_loss': base_strategy['stop_loss'] * dragon_adjustments['stop_loss_multiplier'],
                'holding_period': dragon_adjustments['holding_period'],
                'suggested_actions': self._get_suggested_actions(market_regime, dragon_type),
                'risk_warnings': self._get_risk_warnings(market_regime, dragon_type),
                'entry_timing': self._get_entry_timing_advice(market_regime, dragon_type)
            }
            
            # 确保建议在合理范围内
            advice['suggested_position_ratio'] = max(0.05, min(advice['suggested_position_ratio'], 0.3))
            advice['stop_loss'] = max(0.03, min(advice['stop_loss'], 0.15))
            
            return advice
            
        except Exception as e:
            self.logger.error(f"生成交易建议失败: {e}")
            return self._get_default_advice()
    
    def update_portfolio_risk(self, portfolio_positions: List[Dict[str, Any]], 
                            total_portfolio_value: float) -> Dict[str, float]:
        """
        更新组合风险指标
        """
        try:
            if not portfolio_positions:
                return {'portfolio_risk': 0, 'concentration_risk': 0, 'correlation_risk': 0}
            
            # 计算组合风险指标
            concentration_risk = self._calculate_concentration_risk(portfolio_positions, total_portfolio_value)
            correlation_risk = self._calculate_correlation_risk(portfolio_positions)
            volatility_risk = self._calculate_portfolio_volatility(portfolio_positions)
            
            # 综合组合风险
            portfolio_risk = (concentration_risk * 0.4 + correlation_risk * 0.3 + volatility_risk * 0.3)
            
            # 更新组合风险暴露
            self.portfolio_risk_exposure = portfolio_risk
            
            result = {
                'portfolio_risk': portfolio_risk,
                'concentration_risk': concentration_risk,
                'correlation_risk': correlation_risk,
                'volatility_risk': volatility_risk,
                'risk_level': self._get_portfolio_risk_level(portfolio_risk)
            }
            
            # 记录风险指标
            self._record_risk_metrics(result)
            
            return result
            
        except Exception as e:
            self.logger.error(f"更新组合风险失败: {e}")
            return {'portfolio_risk': 0.5, 'concentration_risk': 0.5, 'correlation_risk': 0.5}
    
    # ==================== 核心风险计算方法 ====================
    
    def _calculate_volatility_adjustment(self, volatility: float, tolerance: float) -> float:
        """计算波动率调整因子"""
        if volatility <= tolerance:
            return 1.0
        elif volatility <= tolerance * 2:
            return 0.7
        elif volatility <= tolerance * 3:
            return 0.4
        else:
            return 0.2
    
    def _get_market_regime_adjustment(self) -> float:
        """获取市场状态调整因子"""
        regime_multipliers = {
            MarketRegime.BULL: 1.2,
            MarketRegime.OSCILLATING: 1.0,
            MarketRegime.TRANSITION: 0.7,
            MarketRegime.BEAR: 0.5
        }
        return regime_multipliers.get(self.current_market_regime, 1.0)
    
    def _calculate_loss_adjustment(self) -> float:
        """计算连败调整因子"""
        if self.consecutive_losses == 0:
            return 1.0
        elif self.consecutive_losses == 1:
            return 0.8
        elif self.consecutive_losses == 2:
            return 0.6
        else:
            return 0.4
    
    def _calculate_portfolio_adjustment(self) -> float:
        """计算组合风险调整因子"""
        if self.portfolio_risk_exposure < 0.3:
            return 1.2
        elif self.portfolio_risk_exposure < 0.6:
            return 1.0
        elif self.portfolio_risk_exposure < 0.8:
            return 0.7
        else:
            return 0.5
    
    def _get_dragon_stop_loss(self, dragon_type: str) -> float:
        """获取龙头类型特定的止损比例"""
        params = self.dragon_specific_params.get(dragon_type, {'stop_loss': 0.08})
        return params['stop_loss']
    
    def _check_time_stop(self, entry_date: str) -> bool:
        """时间止损检查"""
        try:
            entry_dt = datetime.strptime(entry_date, "%Y-%m-%d")
            days_held = (datetime.now() - entry_dt).days
            return days_held > self.stop_loss_days
        except:
            return False
    
    def _check_technical_stop(self, position_data: Dict[str, Any], current_price: float) -> bool:
        """技术面止损检查"""
        try:
            entry_price = position_data['entry_price']
            dragon_type = position_data.get('dragon_type', 'unknown')
            
            # 不同类型龙头有不同的技术止损逻辑
            if dragon_type == 'space_dragon':
                # 空间龙：跌破重要均线或关键支撑
                return current_price < entry_price * 0.92
            elif dragon_type == 'steady_dragon':
                # 中军龙：跌破20日均线
                return current_price < entry_price * 0.94
            else:
                # 默认：跌破入场价5%
                return current_price < entry_price * 0.95
                
        except:
            return False
    
    def _check_market_condition_stop(self, market_condition: str, dragon_type: str) -> bool:
        """市场环境止损检查"""
        try:
            # 熊市环境下，所有龙头都考虑止损
            if market_condition.lower() in ['bear', 'pessimistic']:
                return True
            
            # 不同类型龙头对市场环境的敏感度不同
            if dragon_type == 'space_dragon' and market_condition.lower() in ['neutral', 'pessimistic']:
                return True
                
            return False
        except:
            return False
    
    def _check_profit_protection(self, current_pnl: float, position_size: float) -> bool:
        """盈利保护止损"""
        try:
            # 当盈利回撤超过50%时触发保护
            if current_pnl > position_size * 0.1:  # 曾有10%以上盈利
                current_profit_ratio = current_pnl / position_size
                if current_profit_ratio < 0.05:  # 盈利回撤到5%以下
                    return True
            return False
        except:
            return False
    
    def _get_base_take_profit(self, dragon_type: str) -> float:
        """获取基础止盈比例"""
        base_profits = {
            'space_dragon': 0.20,    # 空间龙目标较高
            'intraday_dragon': 0.15, # 日内龙目标适中
            'steady_dragon': 0.12,   # 中军龙目标较低
            'trend_dragon': 0.18,    # 趋势龙目标较高
            'unknown': 0.15
        }
        return base_profits.get(dragon_type, 0.15)
    
    def _calculate_market_regime_score(self, market_data: pd.DataFrame, technical_indicators: Dict[str, Any]) -> float:
        """计算市场状态得分"""
        try:
            scores = []
            
            # 1. 趋势得分
            if 'trend' in technical_indicators:
                trend_score = self._calculate_trend_score(technical_indicators['trend'])
                scores.append(trend_score)
            
            # 2. 动量得分
            if 'momentum' in technical_indicators:
                momentum_score = self._calculate_momentum_score(technical_indicators['momentum'])
                scores.append(momentum_score)
            
            # 3. 波动率得分
            if 'volatility' in technical_indicators:
                volatility_score = self._calculate_volatility_score(technical_indicators['volatility'])
                scores.append(volatility_score)
            
            # 4. 成交量得分
            if 'volume' in technical_indicators:
                volume_score = self._calculate_volume_score(technical_indicators['volume'])
                scores.append(volume_score)
            
            return np.mean(scores) if scores else 0.5
            
        except Exception as e:
            self.logger.warning(f"计算市场状态得分失败: {e}")
            return 0.5
    
    def _calculate_overall_market_risk(self, market_data: pd.DataFrame, technical_indicators: Dict[str, Any]) -> float:
        """计算整体市场风险"""
        try:
            risk_factors = []
            
            # 波动率风险
            if 'volatility' in technical_indicators:
                volatility = technical_indicators['volatility'].get('historical_volatility', pd.Series([0.3])).iloc[-1]
                vol_risk = min(volatility / 0.4, 1.0)  # 40%年化波动率为最高风险
                risk_factors.append(vol_risk)
            
            # 趋势风险（下跌趋势风险高）
            if 'trend' in technical_indicators:
                trend_direction = technical_indicators['trend'].get('trend_direction', pd.Series([0])).iloc[-1]
                trend_risk = 0.5 - trend_direction * 0.5  # 下跌趋势为高风险
                risk_factors.append(max(0, min(trend_risk, 1)))
            
            # 市场宽度风险
            market_breadth_risk = self._estimate_market_breadth_risk(market_data)
            risk_factors.append(market_breadth_risk)
            
            return np.mean(risk_factors) if risk_factors else 0.5
            
        except Exception as e:
            self.logger.warning(f"计算市场风险失败: {e}")
            return 0.5
    
    def _calculate_concentration_risk(self, positions: List[Dict[str, Any]], total_value: float) -> float:
        """计算集中度风险"""
        try:
            if not positions or total_value <= 0:
                return 0
            
            # 计算持仓集中度
            position_values = [pos.get('current_value', 0) for pos in positions]
            top_3_concentration = sum(sorted(position_values, reverse=True)[:3]) / total_value
            
            # 转换为风险得分
            concentration_risk = min(top_3_concentration / 0.5, 1.0)  # 前3持仓超过50%为高风险
            
            return concentration_risk
            
        except:
            return 0.5
    
    def _calculate_correlation_risk(self, positions: List[Dict[str, Any]]) -> float:
        """计算相关性风险（简化版）"""
        try:
            # 简化处理：计算行业集中度
            industries = [pos.get('industry', 'unknown') for pos in positions]
            unique_industries = len(set(industries))
            total_positions = len(positions)
            
            if total_positions <= 1:
                return 0
            
            # 行业集中度越高，相关性风险越大
            industry_concentration = 1 - (unique_industries / total_positions)
            
            return industry_concentration
            
        except:
            return 0.5
    
    def _calculate_portfolio_volatility(self, positions: List[Dict[str, Any]]) -> float:
        """计算组合波动率风险（简化版）"""
        try:
            if not positions:
                return 0
            
            # 计算平均波动率
            volatilities = [pos.get('volatility', 0.05) for pos in positions]
            avg_volatility = np.mean(volatilities)
            
            # 转换为风险得分
            volatility_risk = min(avg_volatility / 0.1, 1.0)  # 10%波动率为最高风险
            
            return volatility_risk
            
        except:
            return 0.5
    
    # ==================== 交易建议相关方法 ====================
    
    def _get_base_strategy(self, market_regime: MarketRegime) -> Dict[str, Any]:
        """获取基础策略"""
        strategies = {
            MarketRegime.BULL: {
                'position_ratio': 0.8,
                'stop_loss': 0.08,
                'focus_types': ['space_dragon', 'trend_dragon']
            },
            MarketRegime.OSCILLATING: {
                'position_ratio': 0.5,
                'stop_loss': 0.06,
                'focus_types': ['steady_dragon', 'intraday_dragon']
            },
            MarketRegime.BEAR: {
                'position_ratio': 0.3,
                'stop_loss': 0.05,
                'focus_types': ['steady_dragon']
            },
            MarketRegime.TRANSITION: {
                'position_ratio': 0.4,
                'stop_loss': 0.06,
                'focus_types': ['steady_dragon']
            }
        }
        return strategies.get(market_regime, strategies[MarketRegime.OSCILLATING])
    
    def _get_dragon_type_adjustments(self, dragon_type: str) -> Dict[str, float]:
        """获取龙头类型调整参数"""
        adjustments = {
            'space_dragon': {
                'position_multiplier': 0.8,   # 空间龙仓位较低
                'stop_loss_multiplier': 1.2,  # 止损较宽
                'holding_period': '3-7 days'
            },
            'intraday_dragon': {
                'position_multiplier': 0.7,   # 日内龙仓位最低
                'stop_loss_multiplier': 1.0,
                'holding_period': '1-3 days'
            },
            'steady_dragon': {
                'position_multiplier': 1.2,   # 中军龙仓位可较高
                'stop_loss_multiplier': 0.8,  # 止损较紧
                'holding_period': '5-10 days'
            },
            'trend_dragon': {
                'position_multiplier': 1.0,
                'stop_loss_multiplier': 1.0,
                'holding_period': '5-15 days'
            },
            'unknown': {
                'position_multiplier': 0.8,
                'stop_loss_multiplier': 1.0,
                'holding_period': '3-7 days'
            }
        }
        return adjustments.get(dragon_type, adjustments['unknown'])
    
    def _get_suggested_actions(self, market_regime: MarketRegime, dragon_type: str) -> List[str]:
        """获取建议操作"""
        actions = []
        
        # 基于市场状态
        if market_regime == MarketRegime.BULL:
            actions.extend(["积极寻找龙头机会", "可适当提高仓位", "关注板块轮动"])
        elif market_regime == MarketRegime.BEAR:
            actions.extend(["严格控制仓位", "优先选择防御性龙头", "快进快出"])
        else:
            actions.extend(["谨慎操作", "关注市场变化", "灵活调整仓位"])
        
        # 基于龙头类型
        if dragon_type == 'space_dragon':
            actions.extend(["关注连板情况", "设置较宽止损", "注意情绪变化"])
        elif dragon_type == 'steady_dragon':
            actions.extend(["可适当重仓", "设置移动止盈", "关注基本面"])
        
        return actions
    
    def _get_risk_warnings(self, market_regime: MarketRegime, dragon_type: str) -> List[str]:
        """获取风险提示"""
        warnings = []
        
        if market_regime == MarketRegime.BEAR:
            warnings.append("熊市环境，风险较高，建议轻仓操作")
        
        if dragon_type == 'space_dragon':
            warnings.append("空间龙波动较大，注意止损设置")
        elif dragon_type == 'intraday_dragon':
            warnings.append("日内龙机会短暂，需要快速决策")
        
        if self.consecutive_losses >= 2:
            warnings.append(f"连续{self.consecutive_losses}次亏损，建议降低仓位")
        
        if self.portfolio_risk_exposure > 0.7:
            warnings.append("组合风险较高，建议降低仓位")
        
        return warnings
    
    def _get_entry_timing_advice(self, market_regime: MarketRegime, dragon_type: str) -> str:
        """获取入场时机建议"""
        if market_regime == MarketRegime.BULL:
            return "任何回调都是入场机会"
        elif market_regime == MarketRegime.BEAR:
            return "等待明确反弹信号"
        else:
            if dragon_type == 'space_dragon':
                return "开盘强势时入场"
            else:
                return "盘中回调时入场"
    
    def _get_default_advice(self) -> Dict[str, Any]:
        """获取默认建议"""
        return {
            'suggested_position_ratio': 0.1,
            'stop_loss': 0.08,
            'holding_period': '3-7 days',
            'suggested_actions': ['谨慎操作', '关注风险'],
            'risk_warnings': ['市场环境不明，建议观望'],
            'entry_timing': '等待明确信号'
        }
    
    # ==================== 辅助计算方法 ====================
    
    def _calculate_trend_score(self, trend_indicators: Dict) -> float:
        """计算趋势得分"""
        try:
            if 'trend_direction' in trend_indicators:
                direction = trend_indicators['trend_direction'].iloc[-1] if hasattr(trend_indicators['trend_direction'], 'iloc') else 0
                return (direction + 1) / 2  # 转换为0-1
            return 0.5
        except:
            return 0.5
    
    def _calculate_momentum_score(self, momentum_indicators: Dict) -> float:
        """计算动量得分"""
        try:
            if 'rsi' in momentum_indicators:
                rsi = momentum_indicators['rsi'].iloc[-1] if hasattr(momentum_indicators['rsi'], 'iloc') else 50
                # RSI在50以上为正面
                return max(0, min((rsi - 30) / 40, 1))
            return 0.5
        except:
            return 0.5
    
    def _calculate_volatility_score(self, volatility_indicators: Dict) -> float:
        """计算波动率得分（低波动为好）"""
        try:
            if 'historical_volatility' in volatility_indicators:
                vol = volatility_indicators['historical_volatility'].iloc[-1] if hasattr(volatility_indicators['historical_volatility'], 'iloc') else 0.3
                # 波动率越低得分越高
                return max(0, min(1 - vol / 0.6, 1))
            return 0.5
        except:
            return 0.5
    
    def _calculate_volume_score(self, volume_indicators: Dict) -> float:
        """计算成交量得分"""
        try:
            if 'volume_ratio' in volume_indicators:
                ratio = volume_indicators['volume_ratio'].iloc[-1] if hasattr(volume_indicators['volume_ratio'], 'iloc') else 1
                # 量比适中为好
                if 0.8 <= ratio <= 2:
                    return 0.8
                elif 0.5 <= ratio < 0.8 or 2 < ratio <= 3:
                    return 0.5
                else:
                    return 0.2
            return 0.5
        except:
            return 0.5
    
    def _estimate_market_breadth_risk(self, market_data: pd.DataFrame) -> float:
        """估算市场宽度风险（简化版）"""
        # 这里可以接入更复杂的市场宽度分析
        return 0.5
    
    def _assess_risk_level(self, position_ratio: float, volatility: float, dragon_type: str) -> RiskLevel:
        """评估风险等级"""
        risk_score = position_ratio * 0.6 + min(volatility / 0.1, 1) * 0.4
        
        if risk_score < 0.3:
            return RiskLevel.VERY_LOW
        elif risk_score < 0.5:
            return RiskLevel.LOW
        elif risk_score < 0.7:
            return RiskLevel.MEDIUM
        elif risk_score < 0.9:
            return RiskLevel.HIGH
        else:
            return RiskLevel.VERY_HIGH
    
    def _get_portfolio_risk_level(self, portfolio_risk: float) -> str:
        """获取组合风险等级"""
        if portfolio_risk < 0.3:
            return "低风险"
        elif portfolio_risk < 0.5:
            return "中低风险"
        elif portfolio_risk < 0.7:
            return "中等风险"
        elif portfolio_risk < 0.9:
            return "高风险"
        else:
            return "极高风险"
    
    def _record_risk_metrics(self, metrics: Dict[str, float]):
        """记录风险指标"""
        try:
            record = {
                'timestamp': datetime.now(),
                'portfolio_risk': metrics['portfolio_risk'],
                'concentration_risk': metrics['concentration_risk'],
                'market_regime': self.current_market_regime.value
            }
            self.risk_metrics_history.append(record)
            
            # 只保留最近100条记录
            if len(self.risk_metrics_history) > 100:
                self.risk_metrics_history = self.risk_metrics_history[-100:]
                
        except Exception as e:
            self.logger.warning(f"记录风险指标失败: {e}")
    
    def get_sentiment_multiplier(self, sentiment: str) -> float:
        """获取市场情绪乘数"""
        return self.sentiment_multipliers.get(sentiment, 0.8)
    
    def reset_consecutive_losses(self):
        """重置连败计数"""
        self.consecutive_losses = 0
        self.logger.info("连败计数已重置")
    
    def get_risk_report(self) -> Dict[str, Any]:
        """获取风险报告"""
        return {
            'market_regime': self.current_market_regime.value,
            'market_risk': self.overall_market_risk,
            'portfolio_risk': self.portfolio_risk_exposure,
            'consecutive_losses': self.consecutive_losses,
            'max_drawdown': self.max_portfolio_drawdown,
            'recent_metrics': self.risk_metrics_history[-5:] if self.risk_metrics_history else []
        }