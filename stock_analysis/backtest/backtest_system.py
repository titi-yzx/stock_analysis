import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

from stock_analysis.config.config_manager import ConfigManager
from stock_analysis.data.data_fetcher import EnhancedDataFetcher
from stock_analysis.data.database import StockDatabase

class BacktestSystem:
    """专业选股策略回测系统 - 针对A股特性优化"""
    
    def __init__(self, config: ConfigManager, data_fetcher: EnhancedDataFetcher):
        self.config = config
        self.data_fetcher = data_fetcher
        self.logger = logging.getLogger(__name__)
        
        # 回测参数
        self.initial_capital = 100000  # 初始资金10万元
        self.transaction_cost = 0.0015  # 交易成本：买入0.03% + 卖出0.13% = 0.16%
        self.position_limit = 0.2  # 单只股票最大仓位20%
        self.max_positions = 5  # 最大持仓数量
        
        # 回测数据存储
        self.portfolio_records = []
        self.trade_records = []
        self.daily_returns = []
        
    def backtest_strategy(self, start_date: str, end_date: str, 
                         initial_capital: float = 100000) -> Dict[str, Any]:
        """完整的策略回测"""
        self.logger.info(f"开始回测策略: {start_date} 到 {end_date}")
        start_time = datetime.now()
        
        try:
            # 获取交易日序列
            trading_dates = self.get_trading_days(start_date, end_date)
            if not trading_dates:
                self.logger.error("无法获取交易日数据")
                return self._get_empty_results()
            
            # 初始化回测状态
            current_capital = initial_capital
            portfolio = {}  # {stock_code: {'shares':数量, 'cost_price':成本价, 'buy_date':买入日期}}
            cash = initial_capital
            daily_values = []
            
            self.logger.info(f"回测期间: {len(trading_dates)} 个交易日")
            
            # 主回测循环
            for i, current_date in enumerate(trading_dates):
                if i % 50 == 0:  # 每50天打印进度
                    self.logger.info(f"回测进度: {i}/{len(trading_dates)} - {current_date}")
                
                try:
                    # 1. 获取当日推荐股票
                    recommended_stocks = self.simulate_daily_selection(current_date)
                    
                    # 2. 执行卖出逻辑
                    cash = self.execute_sell_strategy(current_date, portfolio, cash)
                    
                    # 3. 执行买入逻辑
                    cash, portfolio = self.execute_buy_strategy(
                        current_date, recommended_stocks, portfolio, cash
                    )
                    
                    # 4. 计算当日投资组合价值
                    portfolio_value = self.calculate_portfolio_value(portfolio, current_date)
                    total_value = cash + portfolio_value
                    
                    # 5. 记录每日绩效
                    daily_record = self.record_daily_performance(
                        current_date, total_value, portfolio, cash, initial_capital
                    )
                    daily_values.append(daily_record)
                    
                except Exception as e:
                    self.logger.warning(f"回测日期 {current_date} 处理失败: {e}")
                    continue
            
            # 计算回测结果
            results = self.calculate_backtest_results(daily_values, initial_capital)
            
            # 添加交易统计
            results.update(self.analyze_trading_behavior())
            
            end_time = datetime.now()
            results['backtest_duration'] = str(end_time - start_time)
            
            self.logger.info(f"回测完成! 总收益率: {results['total_return']:.2f}%")
            
            return results
            
        except Exception as e:
            self.logger.error(f"回测过程发生错误: {e}")
            return self._get_empty_results()

    def get_trading_days(self, start_date: str, end_date: str) -> List[str]:
        """获取交易日序列"""
        try:
            # 使用akshare获取交易日历
            trade_dates_df = self.data_fetcher.get_trading_dates(start_date, end_date)
            if trade_dates_df is not None and not trade_dates_df.empty:
                trading_days = sorted(trade_dates_df['trade_date'].astype(str).tolist())
                return trading_days
            
            # 备用方法：生成工作日序列（简化处理）
            self.logger.warning("使用备用方法生成交易日序列")
            start = datetime.strptime(start_date, '%Y%m%d')
            end = datetime.strptime(end_date, '%Y%m%d')
            dates = pd.date_range(start=start, end=end, freq='D')
            
            # 过滤掉周末（简单处理）
            trading_days = [date.strftime('%Y%m%d') for date in dates 
                          if date.weekday() < 5]  # 0-4为周一到周五
            
            return trading_days
            
        except Exception as e:
            self.logger.error(f"获取交易日失败: {e}")
            return []

    def simulate_daily_selection(self, date: str) -> List[Dict[str, Any]]:
        """模拟历史选股（简化版）"""
        try:
            # 在实际应用中，这里应该调用历史数据的选股逻辑
            # 这里使用简化模拟：随机选择一些股票作为推荐
            
            # 获取当日可交易的股票池
            all_stocks = self.data_fetcher.get_stock_pool(date)
            if not all_stocks:
                return []
            
            # 模拟选股逻辑：选择市值适中的股票
            selected_stocks = []
            for stock_code in all_stocks[:100]:  # 限制数量提高性能
                try:
                    # 获取股票基础信息
                    stock_info = self.data_fetcher.get_stock_basic_info(stock_code)
                    if not stock_info:
                        continue
                    
                    # 简单的选股条件
                    market_cap = stock_info.get('total_mv', 0)
                    if 10 <= market_cap <= 500:  # 市值在10-500亿之间
                        # 模拟龙头得分
                        score = np.random.normal(60, 20)
                        score = max(20, min(100, score))
                        
                        selected_stocks.append({
                            'code': stock_code,
                            'name': stock_info.get('name', ''),
                            'score': score,
                            'industry': stock_info.get('industry', ''),
                            'market_cap': market_cap
                        })
                        
                except Exception:
                    continue
            
            # 按得分排序并返回前N个
            selected_stocks.sort(key=lambda x: x['score'], reverse=True)
            return selected_stocks[:self.max_positions]
            
        except Exception as e:
            self.logger.error(f"模拟选股失败 {date}: {e}")
            return []

    def execute_sell_strategy(self, current_date: str, 
                            portfolio: Dict[str, Any], 
                            cash: float) -> float:
        """执行卖出策略"""
        stocks_to_sell = []
        
        for stock_code, position in portfolio.items():
            try:
                # 获取当前价格
                current_price = self.get_stock_price(stock_code, current_date)
                if current_price is None:
                    continue
                
                cost_price = position['cost_price']
                holding_days = (datetime.strptime(current_date, '%Y%m%d') - 
                              datetime.strptime(position['buy_date'], '%Y%m%d')).days
                
                # 卖出条件
                sell_reason = None
                
                # 条件1: 止损 (-8%)
                if current_price <= cost_price * 0.92:
                    sell_reason = "止损"
                
                # 条件2: 止盈 (+20%)
                elif current_price >= cost_price * 1.20:
                    sell_reason = "止盈"
                
                # 条件3: 持有期超过10天且收益>5%
                elif holding_days > 10 and current_price >= cost_price * 1.05:
                    sell_reason = "达到目标"
                
                # 条件4: 持有期超过20天
                elif holding_days > 20:
                    sell_reason = "持有期结束"
                
                if sell_reason:
                    stocks_to_sell.append((stock_code, position, current_price, sell_reason))
                    
            except Exception as e:
                self.logger.warning(f"检查卖出条件失败 {stock_code}: {e}")
                continue
        
        # 执行卖出
        for stock_code, position, sell_price, reason in stocks_to_sell:
            try:
                shares = position['shares']
                sell_amount = shares * sell_price * (1 - self.transaction_cost)
                cash += sell_amount
                
                # 记录交易
                self.record_trade(
                    stock_code, 'SELL', shares, sell_price, current_date, reason
                )
                
                # 从持仓中移除
                del portfolio[stock_code]
                
                self.logger.debug(f"卖出 {stock_code}: {shares}股, 原因: {reason}")
                
            except Exception as e:
                self.logger.warning(f"卖出执行失败 {stock_code}: {e}")
        
        return cash

    def execute_buy_strategy(self, current_date: str, 
                           recommendations: List[Dict[str, Any]],
                           portfolio: Dict[str, Any], 
                           cash: float) -> Tuple[float, Dict[str, Any]]:
        """执行买入策略"""
        if not recommendations or cash <= 0:
            return cash, portfolio
        
        # 计算可用资金（预留一部分现金）
        available_cash = cash * 0.8
        
        for stock in recommendations:
            if len(portfolio) >= self.max_positions:
                break
                
            if available_cash <= 0:
                break
            
            stock_code = stock['code']
            
            # 检查是否已持有
            if stock_code in portfolio:
                continue
            
            try:
                # 获取当前价格
                current_price = self.get_stock_price(stock_code, current_date)
                if current_price is None or current_price <= 0:
                    continue
                
                # 计算买入数量（单只股票不超过仓位限制）
                max_investment = self.initial_capital * self.position_limit
                shares_to_buy = min(
                    int(available_cash / current_price),
                    int(max_investment / current_price)
                )
                
                # 至少买100股
                if shares_to_buy < 100:
                    continue
                
                # 计算买入金额
                buy_amount = shares_to_buy * current_price * (1 + self.transaction_cost)
                
                if buy_amount > available_cash:
                    continue
                
                # 执行买入
                portfolio[stock_code] = {
                    'shares': shares_to_buy,
                    'cost_price': current_price,
                    'buy_date': current_date,
                    'score': stock['score']
                }
                
                cash -= buy_amount
                available_cash -= buy_amount
                
                # 记录交易
                self.record_trade(
                    stock_code, 'BUY', shares_to_buy, current_price, current_date, "策略买入"
                )
                
                self.logger.debug(f"买入 {stock_code}: {shares_to_buy}股, 价格: {current_price}")
                
            except Exception as e:
                self.logger.warning(f"买入执行失败 {stock_code}: {e}")
                continue
        
        return cash, portfolio

    def get_stock_price(self, stock_code: str, date: str) -> Optional[float]:
        """获取股票在指定日期的价格"""
        try:
            # 获取历史数据
            end_date = (datetime.strptime(date, '%Y%m%d') + timedelta(days=1)).strftime('%Y%m%d')
            stock_data = self.data_fetcher.get_stock_data(
                stock_code, start_date=date, end_date=end_date
            )
            
            if stock_data is not None and not stock_data.empty:
                return stock_data.iloc[0]['收盘']  # 使用收盘价
            
            return None
        except Exception as e:
            self.logger.debug(f"获取股票价格失败 {stock_code} {date}: {e}")
            return None

    def calculate_portfolio_value(self, portfolio: Dict[str, Any], 
                                date: str) -> float:
        """计算投资组合市值"""
        total_value = 0.0
        
        for stock_code, position in portfolio.items():
            try:
                current_price = self.get_stock_price(stock_code, date)
                if current_price is not None:
                    total_value += position['shares'] * current_price
            except Exception:
                continue
        
        return total_value

    def record_daily_performance(self, date: str, total_value: float,
                               portfolio: Dict[str, Any], cash: float,
                               initial_capital: float) -> Dict[str, Any]:
        """记录每日绩效"""
        daily_return = (total_value / initial_capital - 1) * 100
        
        record = {
            'date': date,
            'total_value': total_value,
            'cash': cash,
            'portfolio_value': total_value - cash,
            'daily_return': daily_return,
            'positions_count': len(portfolio),
            'positions': list(portfolio.keys())
        }
        
        self.portfolio_records.append(record)
        return record

    def record_trade(self, stock_code: str, action: str, shares: int,
                    price: float, date: str, reason: str):
        """记录交易"""
        trade_record = {
            'date': date,
            'stock_code': stock_code,
            'action': action,
            'shares': shares,
            'price': price,
            'amount': shares * price,
            'reason': reason
        }
        
        self.trade_records.append(trade_record)

    def calculate_backtest_results(self, daily_values: List[Dict[str, Any]],
                                 initial_capital: float) -> Dict[str, Any]:
        """计算回测结果指标"""
        if not daily_values:
            return self._get_empty_results()
        
        try:
            df = pd.DataFrame(daily_values)
            df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')
            df.set_index('date', inplace=True)
            
            # 基础收益指标
            total_return = (df['total_value'].iloc[-1] / initial_capital - 1) * 100
            annualized_return = self._calculate_annualized_return(df, initial_capital)
            
            # 风险指标
            max_drawdown = self._calculate_max_drawdown(df['total_value'])
            volatility = df['daily_return'].std()
            sharpe_ratio = self._calculate_sharpe_ratio(df, annualized_return)
            
            # 交易统计
            win_rate = self._calculate_win_rate()
            profit_factor = self._calculate_profit_factor()
            
            # 持仓分析
            avg_positions = df['positions_count'].mean()
            max_positions = df['positions_count'].max()
            
            results = {
                'total_return': total_return,
                'annualized_return': annualized_return,
                'max_drawdown': max_drawdown,
                'volatility': volatility,
                'sharpe_ratio': sharpe_ratio,
                'win_rate': win_rate,
                'profit_factor': profit_factor,
                'avg_positions': avg_positions,
                'max_positions': max_positions,
                'total_trades': len(self.trade_records),
                'final_value': df['total_value'].iloc[-1],
                'initial_capital': initial_capital
            }
            
            return results
            
        except Exception as e:
            self.logger.error(f"计算回测结果失败: {e}")
            return self._get_empty_results()

    def _calculate_annualized_return(self, df: pd.DataFrame, 
                                   initial_capital: float) -> float:
        """计算年化收益率"""
        try:
            total_return = df['total_value'].iloc[-1] / initial_capital - 1
            trading_days = len(df)
            annualized_return = (1 + total_return) ** (252 / trading_days) - 1
            return annualized_return * 100
        except Exception:
            return 0.0

    def _calculate_max_drawdown(self, portfolio_values: pd.Series) -> float:
        """计算最大回撤"""
        try:
            peak = portfolio_values.expanding().max()
            drawdown = (portfolio_values - peak) / peak
            max_drawdown = drawdown.min() * 100
            return abs(max_drawdown)
        except Exception:
            return 0.0

    def _calculate_sharpe_ratio(self, df: pd.DataFrame, 
                              annualized_return: float) -> float:
        """计算夏普比率"""
        try:
            risk_free_rate = 0.03  # 假设无风险利率3%
            excess_return = (annualized_return - risk_free_rate) / 100
            volatility = df['daily_return'].std() / 100
            
            if volatility == 0:
                return 0.0
                
            sharpe_ratio = excess_return / volatility * np.sqrt(252)
            return sharpe_ratio
        except Exception:
            return 0.0

    def _calculate_win_rate(self) -> float:
        """计算胜率"""
        if not self.trade_records:
            return 0.0
        
        # 简化计算：基于交易记录计算胜率
        # 在实际应用中需要更复杂的盈亏计算
        profitable_trades = len([t for t in self.trade_records 
                               if t['action'] == 'SELL' and t['reason'] in ['止盈', '达到目标']])
        total_sell_trades = len([t for t in self.trade_records 
                               if t['action'] == 'SELL'])
        
        if total_sell_trades == 0:
            return 0.0
            
        return (profitable_trades / total_sell_trades) * 100

    def _calculate_profit_factor(self) -> float:
        """计算盈利因子"""
        # 简化实现
        return 1.0  # 在实际应用中需要计算总盈利/总亏损

    def analyze_trading_behavior(self) -> Dict[str, Any]:
        """分析交易行为"""
        if not self.trade_records:
            return {}
        
        try:
            trades_df = pd.DataFrame(self.trade_records)
            
            # 交易频率分析
            buy_trades = trades_df[trades_df['action'] == 'BUY']
            sell_trades = trades_df[trades_df['action'] == 'SELL']
            
            trading_behavior = {
                'total_buy_trades': len(buy_trades),
                'total_sell_trades': len(sell_trades),
                'avg_trade_amount': trades_df['amount'].mean(),
                'most_traded_stocks': self._get_most_traded_stocks(trades_df),
                'sell_reasons': trades_df['reason'].value_counts().to_dict()
            }
            
            return trading_behavior
            
        except Exception as e:
            self.logger.error(f"分析交易行为失败: {e}")
            return {}

    def _get_most_traded_stocks(self, trades_df: pd.DataFrame) -> Dict[str, int]:
        """获取交易最频繁的股票"""
        try:
            stock_trade_count = trades_df['stock_code'].value_counts().head(5)
            return stock_trade_count.to_dict()
        except Exception:
            return {}

    def _get_empty_results(self) -> Dict[str, Any]:
        """获取空的回测结果"""
        return {
            'total_return': 0,
            'annualized_return': 0,
            'max_drawdown': 0,
            'volatility': 0,
            'sharpe_ratio': 0,
            'win_rate': 0,
            'profit_factor': 0,
            'avg_positions': 0,
            'max_positions': 0,
            'total_trades': 0,
            'final_value': self.initial_capital,
            'initial_capital': self.initial_capital,
            'error': '回测失败'
        }

    def generate_backtest_report(self, results: Dict[str, Any]) -> str:
        """生成回测报告"""
        report = []
        report.append("=" * 60)
        report.append("           选股策略回测报告")
        report.append("=" * 60)
        report.append("")
        
        # 基本绩效指标
        report.append("【绩效指标】")
        report.append(f"总收益率: {results.get('total_return', 0):.2f}%")
        report.append(f"年化收益率: {results.get('annualized_return', 0):.2f}%")
        report.append(f"最大回撤: {results.get('max_drawdown', 0):.2f}%")
        report.append(f"夏普比率: {results.get('sharpe_ratio', 0):.2f}")
        report.append(f"波动率: {results.get('volatility', 0):.2f}%")
        report.append("")
        
        # 交易统计
        report.append("【交易统计】")
        report.append(f"总交易次数: {results.get('total_trades', 0)}")
        report.append(f"胜率: {results.get('win_rate', 0):.2f}%")
        report.append(f"平均持仓数量: {results.get('avg_positions', 0):.1f}")
        report.append(f"最大持仓数量: {results.get('max_positions', 0)}")
        report.append("")
        
        # 资金变化
        initial_capital = results.get('initial_capital', self.initial_capital)
        final_value = results.get('final_value', initial_capital)
        report.append("【资金变化】")
        report.append(f"初始资金: {initial_capital:,.2f}元")
        report.append(f"最终价值: {final_value:,.2f}元")
        report.append(f"净收益: {final_value - initial_capital:,.2f}元")
        report.append("")
        
        # 交易行为分析
        trading_behavior = results.get('trading_behavior', {})
        if trading_behavior:
            report.append("【交易行为分析】")
            report.append(f"买入交易次数: {trading_behavior.get('total_buy_trades', 0)}")
            report.append(f"卖出交易次数: {trading_behavior.get('total_sell_trades', 0)}")
            report.append(f"平均交易金额: {trading_behavior.get('avg_trade_amount', 0):.2f}元")
            report.append("")
            
            # 卖出原因统计
            sell_reasons = trading_behavior.get('sell_reasons', {})
            if sell_reasons:
                report.append("卖出原因统计:")
                for reason, count in sell_reasons.items():
                    report.append(f"  {reason}: {count}次")
        
        report.append("")
        report.append("【评估结论】")
        if results.get('total_return', 0) > 0:
            if results.get('sharpe_ratio', 0) > 1:
                report.append("✅ 策略表现优秀：正收益且风险调整后收益良好")
            else:
                report.append("⚠️ 策略有收益但风险较高，建议优化风险控制")
        else:
            report.append("❌ 策略表现不佳，需要重新评估选股逻辑")
        
        report.append("")
        report.append("=" * 60)
        
        return "\n".join(report)

    def save_backtest_results(self, results: Dict[str, Any], 
                            filename: str = None) -> str:
        """保存回测结果"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"backtest_results_{timestamp}.txt"
        
        try:
            report = self.generate_backtest_report(results)
            
            output_dir = self.config.get('report.output_directory', 'reports')
            os.makedirs(output_dir, exist_ok=True)
            filepath = os.path.join(output_dir, filename)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(report)
            
            self.logger.info(f"回测报告已保存: {filepath}")
            return filepath
            
        except Exception as e:
            self.logger.error(f"保存回测结果失败: {e}")
            return ""

    def run_comprehensive_backtest(self, test_periods: List[Tuple[str, str]] = None):
        """运行综合回测（多个时间段）"""
        if test_periods is None:
            # 默认测试时间段
            test_periods = [
                ('20230101', '20230331'),  # Q1 2023
                ('20230401', '20230630'),  # Q2 2023
                ('20230701', '20230930'),  # Q3 2023
                ('20231001', '20231231'),  # Q4 2023
            ]
        
        all_results = {}
        
        for i, (start_date, end_date) in enumerate(test_periods, 1):
            self.logger.info(f"运行第 {i}/{len(test_periods)} 个回测周期: {start_date}-{end_date}")
            
            # 重置回测状态
            self.portfolio_records = []
            self.trade_records = []
            self.daily_returns = []
            
            # 运行回测
            results = self.backtest_strategy(start_date, end_date)
            all_results[f"period_{i}"] = results
            
            # 保存单个周期报告
            self.save_backtest_results(results, f"backtest_period_{i}.txt")
        
        # 生成综合报告
        comprehensive_report = self.generate_comprehensive_report(all_results)
        self.save_comprehensive_report(comprehensive_report)
        
        return all_results

    def generate_comprehensive_report(self, all_results: Dict[str, Any]) -> str:
        """生成综合回测报告"""
        report = []
        report.append("=" * 70)
        report.append("             选股策略综合回测报告")
        report.append("=" * 70)
        report.append("")
        
        # 汇总各周期表现
        total_returns = []
        max_drawdowns = []
        sharpe_ratios = []
        
        for period_name, results in all_results.items():
            report.append(f"【{period_name}】")
            report.append(f"  总收益率: {results.get('total_return', 0):.2f}%")
            report.append(f"  最大回撤: {results.get('max_drawdown', 0):.2f}%")
            report.append(f"  夏普比率: {results.get('sharpe_ratio', 0):.2f}")
            report.append("")
            
            total_returns.append(results.get('total_return', 0))
            max_drawdowns.append(results.get('max_drawdown', 0))
            sharpe_ratios.append(results.get('sharpe_ratio', 0))
        
        # 统计指标
        if total_returns:
            report.append("【统计汇总】")
            report.append(f"平均收益率: {np.mean(total_returns):.2f}%")
            report.append(f"收益率标准差: {np.std(total_returns):.2f}%")
            report.append(f"最大回撤平均值: {np.mean(max_drawdowns):.2f}%")
            report.append(f"夏普比率平均值: {np.mean(sharpe_ratios):.2f}")
            report.append(f"正收益周期: {sum(1 for r in total_returns if r > 0)}/{len(total_returns)}")
        
        report.append("")
        report.append("=" * 70)
        
        return "\n".join(report)

    def save_comprehensive_report(self, report: str):
        """保存综合报告"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"comprehensive_backtest_report_{timestamp}.txt"
            
            output_dir = self.config.get('report.output_directory', 'reports')
            os.makedirs(output_dir, exist_ok=True)
            filepath = os.path.join(output_dir, filename)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(report)
            
            self.logger.info(f"综合回测报告已保存: {filepath}")
            
        except Exception as e:
            self.logger.error(f"保存综合报告失败: {e}")

# 使用示例
def run_backtest_demo():
    """运行回测演示"""
    config = ConfigManager.get_instance()
    data_fetcher = EnhancedDataFetcher(config)
    
    backtester = BacktestSystem(config, data_fetcher)
    
    # 单次回测
    results = backtester.backtest_strategy('20230101', '20231231')
    
    # 生成报告
    report = backtester.generate_backtest_report(results)
    print(report)
    
    # 保存结果
    backtester.save_backtest_results(results)
    
    return results

if __name__ == "__main__":
    run_backtest_demo()