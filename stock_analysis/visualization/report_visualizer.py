import os
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import logging
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from stock_analysis.config.config_manager import ConfigManager
from stock_analysis.data.database import StockDatabase

class ReportVisualizer:
    """增强版报告可视化类 - 支持更多图表类型和交互功能"""
    
    def __init__(self, config: ConfigManager, db_manager: StockDatabase):
        self.config = config
        self.db_manager = db_manager
        self.output_directory = self.config.get('report.output_directory', 'reports')
        self.performance_dashboard_path = self.config.get('report.performance_dashboard_path', 
                                                         'reports/performance_dashboard.html')
        self.charts_theme = self.config.get('report.charts_theme', 'plotly_white')
        self.logger = logging.getLogger(__name__)
        
        # 创建输出目录
        os.makedirs(self.output_directory, exist_ok=True)

    def create_comprehensive_dashboard(self, analysis_results: Dict[str, Any], 
                                     output_path: Optional[str] = None) -> bool:
        """创建综合仪表板 - 包含所有关键分析"""
        if output_path is None:
            output_path = os.path.join(self.output_directory, 
                                     f"comprehensive_dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html")
        
        try:
            # 创建包含多个子图的仪表板
            fig = make_subplots(
                rows=3, cols=3,
                subplot_titles=(
                    '龙头股得分分布', '行业强度对比', '资金流向分析',
                    '市场情绪趋势', '个股表现雷达图', '风险收益散点图',
                    '时间序列分析', '板块轮动热力图', '绩效指标汇总'
                ),
                specs=[
                    [{"type": "histogram"}, {"type": "bar"}, {"type": "scatter"}],
                    [{"type": "scatter"}, {"type": "scatterpolar"}, {"type": "scatter"}],
                    [{"type": "scatter"}, {"type": "heatmap"}, {"type": "table"}]
                ],
                vertical_spacing=0.08,
                horizontal_spacing=0.08,
                row_heights=[0.3, 0.3, 0.4]
            )
            
            # 添加各个图表
            self._add_score_distribution(fig, analysis_results, 1, 1)
            self._add_industry_strength(fig, analysis_results, 1, 2)
            self._add_capital_flow_analysis(fig, analysis_results, 1, 3)
            self._add_market_sentiment_trend(fig, analysis_results, 2, 1)
            self._add_stock_radar_chart(fig, analysis_results, 2, 2)
            self._add_risk_return_scatter(fig, analysis_results, 2, 3)
            self._add_time_series_analysis(fig, analysis_results, 3, 1)
            self._add_sector_rotation_heatmap(fig, analysis_results, 3, 2)
            self._add_performance_summary_table(fig, analysis_results, 3, 3)
            
            # 更新布局
            fig.update_layout(
                height=1200,
                title_text="龙头股分析综合仪表板",
                showlegend=True,
                template=self.charts_theme,
                font=dict(size=10)
            )
            
            # 保存图表
            fig.write_html(output_path)
            self.logger.info(f"综合仪表板已保存到: {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"创建综合仪表板失败: {e}")
            return False

    def create_performance_dashboard(self, tracking_data: pd.DataFrame, 
                                   output_path: Optional[str] = None) -> bool:
        """创建专业绩效仪表板"""
        if output_path is None:
            output_path = self.performance_dashboard_path
            
        try:
            # 创建包含多个分析维度的仪表板
            fig = make_subplots(
                rows=3, cols=3,
                subplot_titles=(
                    '累计收益曲线', '最大回撤分析', '月度收益分布',
                    '夏普比率趋势', '波动率分析', '胜率统计',
                    '行业收益对比', '个股权重分布', '风险指标汇总'
                ),
                specs=[
                    [{"secondary_y": True}, {"secondary_y": True}, {"type": "histogram"}],
                    [{"type": "scatter"}, {"type": "bar"}, {"type": "bar"}],
                    [{"type": "bar"}, {"type": "pie"}, {"type": "table"}]
                ],
                vertical_spacing=0.1,
                horizontal_spacing=0.1
            )
            
            # 添加各种绩效图表
            self._add_cumulative_returns_chart(fig, tracking_data, 1, 1)
            self._add_drawdown_analysis(fig, tracking_data, 1, 2)
            self._add_monthly_returns_distribution(fig, tracking_data, 1, 3)
            self._add_sharpe_trend(fig, tracking_data, 2, 1)
            self._add_volatility_analysis(fig, tracking_data, 2, 2)
            self._add_win_rate_stats(fig, tracking_data, 2, 3)
            self._add_industry_performance(fig, tracking_data, 3, 1)
            self._add_stock_weight_distribution(fig, tracking_data, 3, 2)
            self._add_risk_metrics_table(fig, tracking_data, 3, 3)
            
            fig.update_layout(
                height=1000,
                title_text="专业绩效分析仪表板",
                showlegend=True,
                template=self.charts_theme
            )
            
            fig.write_html(output_path)
            self.logger.info(f"绩效仪表板已保存到: {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"创建绩效仪表板失败: {e}")
            return False

    def create_interactive_stock_analysis(self, stock_data: Dict[str, Any], 
                                        output_path: Optional[str] = None) -> bool:
        """创建个股交互式分析报告"""
        if output_path is None:
            output_path = os.path.join(self.output_directory, 
                                     f"stock_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html")
        
        try:
            fig = make_subplots(
                rows=2, cols=3,
                subplot_titles=(
                    '价格走势与技术指标', '成交量分析', '相对强度',
                    '资金流向', '波动率分析', '风险评估'
                ),
                specs=[
                    [{"colspan": 2}, None, {"type": "scatter"}],
                    [{"type": "bar"}, {"type": "scatter"}, {"type": "scatter"}]
                ],
                vertical_spacing=0.1
            )
            
            self._add_price_technical_chart(fig, stock_data, 1, 1)
            self._add_volume_analysis(fig, stock_data, 2, 1)
            self._add_relative_strength(fig, stock_data, 1, 3)
            self._add_capital_flow(fig, stock_data, 2, 2)
            self._add_volatility_chart(fig, stock_data, 2, 3)
            
            fig.update_layout(
                height=800,
                title_text=f"{stock_data.get('name', '个股')}深度分析",
                template=self.charts_theme
            )
            
            fig.write_html(output_path)
            return True
            
        except Exception as e:
            self.logger.error(f"创建个股分析失败: {e}")
            return False

    def _add_score_distribution(self, fig, analysis_results, row, col):
        """添加得分分布图表"""
        try:
            scores = []
            for industry_name, dragon_heads in analysis_results.get('industry_dragon_heads', {}).items():
                if hasattr(dragon_heads, 'to_dict'):
                    for stock in dragon_heads.to_dict('records'):
                        scores.append(stock.get('得分', 0))
                else:
                    for stock in dragon_heads:
                        scores.append(stock.get('得分', 0))
            
            if scores:
                fig.add_trace(
                    go.Histogram(
                        x=scores, 
                        nbinsx=20, 
                        name='得分分布',
                        marker_color='lightblue',
                        opacity=0.7
                    ),
                    row=row, col=col
                )
                
                # 添加平均线
                avg_score = np.mean(scores)
                fig.add_vline(
                    x=avg_score, 
                    line_dash="dash", 
                    line_color="red",
                    annotation_text=f"平均分: {avg_score:.1f}",
                    row=row, col=col
                )
        except Exception as e:
            self.logger.debug(f"添加得分分布失败: {e}")

    def _add_industry_strength(self, fig, analysis_results, row, col):
        """添加工行业强度对比图表"""
        try:
            industries = []
            strengths = []
            colors = []
            
            hot_industries = analysis_results.get('hot_industries', pd.DataFrame())
            if hasattr(hot_industries, 'iterrows'):
                for _, row_data in hot_industries.iterrows():
                    industries.append(row_data.get('板块名称', ''))
                    strength = row_data.get('强度', 0)
                    strengths.append(strength)
                    
                    # 根据强度设置颜色
                    if strength > 0.7:
                        colors.append('green')
                    elif strength > 0.5:
                        colors.append('lightgreen')
                    elif strength > 0.3:
                        colors.append('yellow')
                    else:
                        colors.append('red')
            
            if industries and strengths:
                fig.add_trace(
                    go.Bar(
                        x=industries, 
                        y=strengths, 
                        name='行业强度',
                        marker_color=colors,
                        text=strengths,
                        texttemplate='%{text:.2f}',
                        textposition='outside'
                    ),
                    row=row, col=col
                )
        except Exception as e:
            self.logger.debug(f"添加行业强度失败: {e}")

    def _add_capital_flow_analysis(self, fig, analysis_results, row, col):
        """添加资金流向分析"""
        try:
            # 模拟资金流向数据 - 实际应用中应从数据源获取
            dates = pd.date_range(end=pd.Timestamp.now(), periods=20, freq='D')
            main_flow = np.random.randn(20).cumsum() + 10
            retail_flow = np.random.randn(20).cumsum() - 5
            
            fig.add_trace(
                go.Scatter(
                    x=dates, y=main_flow, 
                    name='主力资金', 
                    line=dict(color='green', width=2)
                ),
                row=row, col=col
            )
            
            fig.add_trace(
                go.Scatter(
                    x=dates, y=retail_flow, 
                    name='散户资金', 
                    line=dict(color='red', width=2)
                ),
                row=row, col=col
            )
        except Exception as e:
            self.logger.debug(f"添加资金流向分析失败: {e}")

    def _add_market_sentiment_trend(self, fig, analysis_results, row, col):
        """添加市场情绪趋势"""
        try:
            # 模拟情绪数据
            dates = pd.date_range(end=pd.Timestamp.now(), periods=30, freq='D')
            sentiment = np.sin(np.linspace(0, 4*np.pi, 30)) * 0.4 + 0.5
            
            fig.add_trace(
                go.Scatter(
                    x=dates, y=sentiment, 
                    name='市场情绪', 
                    line=dict(color='blue', width=3),
                    fill='tozeroy'
                ),
                row=row, col=col
            )
            
            # 添加情绪分界线
            fig.add_hline(y=0.7, line_dash="dash", line_color="green", row=row, col=col)
            fig.add_hline(y=0.3, line_dash="dash", line_color="red", row=row, col=col)
        except Exception as e:
            self.logger.debug(f"添加市场情绪趋势失败: {e}")

    def _add_cumulative_returns_chart(self, fig, tracking_data, row, col):
        """添加累计收益曲线"""
        try:
            cumulative_returns = self._calculate_cumulative_returns(tracking_data)
            if not cumulative_returns.empty:
                fig.add_trace(
                    go.Scatter(
                        x=cumulative_returns.index, 
                        y=cumulative_returns.values, 
                        name='累计收益',
                        line=dict(color='green', width=3)
                    ),
                    row=row, col=col
                )
        except Exception as e:
            self.logger.debug(f"添加累计收益曲线失败: {e}")

    def _add_drawdown_analysis(self, fig, tracking_data, row, col):
        """添加回撤分析"""
        try:
            cumulative_returns = self._calculate_cumulative_returns(tracking_data)
            drawdown = self._calculate_drawdown(cumulative_returns)
            
            if not drawdown.empty:
                fig.add_trace(
                    go.Scatter(
                        x=drawdown.index, 
                        y=drawdown.values, 
                        name='回撤',
                        fill='tozeroy',
                        line=dict(color='red', width=2)
                    ),
                    row=row, col=col
                )
        except Exception as e:
            self.logger.debug(f"添加回撤分析失败: {e}")

    def _calculate_cumulative_returns(self, tracking_data: pd.DataFrame) -> pd.Series:
        """计算累计收益"""
        try:
            if tracking_data.empty:
                return pd.Series()
                
            daily_returns = tracking_data.groupby('track_date')['pct_change'].mean()
            cumulative_returns = (1 + daily_returns / 100).cumprod()
            return cumulative_returns
        except Exception as e:
            self.logger.error(f"计算累计收益失败: {e}")
            return pd.Series()

    def _calculate_drawdown(self, cumulative_returns: pd.Series) -> pd.Series:
        """计算回撤"""
        try:
            running_max = cumulative_returns.expanding().max()
            drawdown = (cumulative_returns - running_max) / running_max
            return drawdown
        except Exception as e:
            self.logger.error(f"计算回撤失败: {e}")
            return pd.Series()

    def _add_stock_radar_chart(self, fig, analysis_results, row, col):
        """添加个股雷达图"""
        try:
            # 选取得分最高的股票进行雷达图分析
            top_stock = None
            max_score = -1
            
            for industry_name, dragon_heads in analysis_results.get('industry_dragon_heads', {}).items():
                if hasattr(dragon_heads, 'to_dict'):
                    for stock in dragon_heads.to_dict('records'):
                        if stock.get('得分', 0) > max_score:
                            max_score = stock.get('得分', 0)
                            top_stock = stock
            
            if top_stock:
                analysis = top_stock.get('龙头分析', {})
                categories = ['技术强度', '资金流向', '行业地位', '基本面', '市场情绪']
                values = [
                    analysis.get('technical_strength', 0) * 100,
                    analysis.get('capital_flow', 0) * 100,
                    analysis.get('industry_rank', 0) * 100,
                    analysis.get('fundamental_support', 0) * 100,
                    analysis.get('market_sentiment', 0) * 100
                ]
                
                fig.add_trace(
                    go.Scatterpolar(
                        r=values,
                        theta=categories,
                        fill='toself',
                        name=f"{top_stock.get('名称', '顶级股票')}分析",
                        line=dict(color='blue', width=2)
                    ),
                    row=row, col=col
                )
        except Exception as e:
            self.logger.debug(f"添加雷达图失败: {e}")

    def _add_risk_return_scatter(self, fig, analysis_results, row, col):
        """添加风险收益散点图"""
        try:
            stocks_data = []
            
            for industry_name, dragon_heads in analysis_results.get('industry_dragon_heads', {}).items():
                if hasattr(dragon_heads, 'to_dict'):
                    for stock in dragon_heads.to_dict('records'):
                        analysis = stock.get('龙头分析', {})
                        stocks_data.append({
                            'name': stock.get('名称', ''),
                            'return': stock.get('涨跌幅', 0),
                            'risk': analysis.get('volatility', 0.1) * 100,
                            'score': stock.get('得分', 0),
                            'industry': industry_name
                        })
            
            if stocks_data:
                df = pd.DataFrame(stocks_data)
                fig.add_trace(
                    go.Scatter(
                        x=df['risk'],
                        y=df['return'],
                        mode='markers',
                        marker=dict(
                            size=df['score']/2,
                            color=df['score'],
                            colorscale='Viridis',
                            showscale=True
                        ),
                        text=df['name'],
                        name='风险收益分布'
                    ),
                    row=row, col=col
                )
        except Exception as e:
            self.logger.debug(f"添加风险收益散点图失败: {e}")

    def create_detailed_analysis_report(self, analysis_results: Dict[str, Any], 
                                      output_path: Optional[str] = None) -> str:
        """创建详细的分析报告（HTML格式）"""
        if output_path is None:
            output_path = os.path.join(self.output_directory, 
                                     f"detailed_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html")
        
        try:
            # 提取分析结果
            hot_industries = analysis_results.get('hot_industries', pd.DataFrame())
            industry_dragon_heads = analysis_results.get('industry_dragon_heads', {})
            market_sentiment = analysis_results.get('market_sentiment', '未知')
            market_cycle = analysis_results.get('market_cycle', '未知')
            strategy_advice = analysis_results.get('strategy_advice', '未知')
            
            # 生成报告内容
            html_content = self._generate_html_report(
                hot_industries, industry_dragon_heads, 
                market_sentiment, market_cycle, strategy_advice
            )
            
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            
            self.logger.info(f"详细分析报告已保存到: {output_path}")
            return output_path
            
        except Exception as e:
            self.logger.error(f"创建详细分析报告失败: {e}")
            return ""

    def _generate_html_report(self, hot_industries, industry_dragon_heads, 
                            market_sentiment, market_cycle, strategy_advice) -> str:
        """生成HTML报告内容"""
        
        # 生成热点板块表格
        industry_table = ""
        if hasattr(hot_industries, 'iterrows'):
            for i, (_, row) in enumerate(hot_industries.iterrows(), 1):
                industry_table += f"""
                <tr>
                    <td>{i}</td>
                    <td>{row.get('板块名称', '')}</td>
                    <td style="color: {'red' if row.get('涨跌幅', 0) > 0 else 'green'}">{row.get('涨跌幅', 0):.2f}%</td>
                    <td>{row.get('强度', 0):.2f}</td>
                    <td>{row.get('上涨家数', 0) if '上涨家数' in row else 'N/A'}</td>
                </tr>
                """
        
        # 生成龙头股表格
        dragon_stocks_table = ""
        all_dragon_heads = []
        
        for industry_name, dragon_heads in industry_dragon_heads.items():
            if hasattr(dragon_heads, 'iterrows') and len(dragon_heads) > 0:
                dragon_stocks_table += f"""
                <div class="industry-section">
                    <h3>{industry_name}</h3>
                    <table>
                        <thead>
                            <tr>
                                <th>排名</th>
                                <th>代码</th>
                                <th>名称</th>
                                <th>类型</th>
                                <th>得分</th>
                                <th>最新价</th>
                                <th>涨跌幅</th>
                                <th>量比</th>
                            </tr>
                        </thead>
                        <tbody>
                """
                
                for i, (_, row) in enumerate(dragon_heads.iterrows(), 1):
                    pct_change = row.get('涨跌幅', 0)
                    dragon_stocks_table += f"""
                    <tr>
                        <td>{i}</td>
                        <td>{row.get('代码', '')}</td>
                        <td>{row.get('名称', '')}</td>
                        <td><span class="dragon-type {row.get('类型', '').replace('龙', '')}">{row.get('类型', '')}</span></td>
                        <td><span class="score-badge">{row.get('得分', 0):.1f}</span></td>
                        <td>{row.get('最新价', 0):.2f}</td>
                        <td style="color: {'red' if pct_change > 0 else 'green'}">{pct_change:.2f}%</td>
                        <td>{row.get('成交量比', 0):.2f}</td>
                    </tr>
                    """
                    all_dragon_heads.append(row)
                
                dragon_stocks_table += """
                        </tbody>
                    </table>
                </div>
                """
        
        # 生成综合推荐
        top_recommendations = ""
        if all_dragon_heads:
            all_dragon_heads_df = pd.DataFrame(all_dragon_heads)
            top_dragons = all_dragon_heads_df.sort_values('得分', ascending=False).head(5)
            
            for i, (_, row) in enumerate(top_dragons.iterrows(), 1):
                analysis = row.get('龙头分析', {})
                top_recommendations += f"""
                <div class="recommendation-card">
                    <div class="card-header">
                        <span class="rank">#{i}</span>
                        <h4>{row.get('名称', '')} ({row.get('代码', '')})</h4>
                        <span class="dragon-type {row.get('类型', '').replace('龙', '')}">{row.get('类型', '')}</span>
                    </div>
                    <div class="card-body">
                        <div class="score">综合得分: <strong>{row.get('得分', 0):.1f}</strong></div>
                        <div class="metrics">
                            <span>价格: {row.get('最新价', 0):.2f}</span>
                            <span>涨跌: <span style="color: {'red' if row.get('涨跌幅', 0) > 0 else 'green'}">{row.get('涨跌幅', 0):.2f}%</span></span>
                            <span>量比: {row.get('成交量比', 0):.2f}</span>
                        </div>
                        <div class="analysis">
                            技术强度: {analysis.get('technical_strength', 0):.2f} | 
                            资金流向: {analysis.get('capital_flow', 0):.2f} | 
                            行业排名: {analysis.get('industry_rank', 0):.2f}
                        </div>
                    </div>
                </div>
                """
        
        html_template = f"""
        <!DOCTYPE html>
        <html lang="zh-CN">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>龙头股分析详细报告</title>
            <style>
                :root {{
                    --primary-color: #2c3e50;
                    --secondary-color: #3498db;
                    --success-color: #27ae60;
                    --warning-color: #f39c12;
                    --danger-color: #e74c3c;
                    --light-bg: #f8f9fa;
                    --border-color: #dee2e6;
                }}
                
                * {{
                    margin: 0;
                    padding: 0;
                    box-sizing: border-box;
                }}
                
                body {{
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    line-height: 1.6;
                    color: #333;
                    background-color: var(--light-bg);
                }}
                
                .container {{
                    max-width: 1200px;
                    margin: 0 auto;
                    padding: 20px;
                }}
                
                .header {{
                    background: linear-gradient(135deg, var(--primary-color), var(--secondary-color));
                    color: white;
                    padding: 30px;
                    border-radius: 10px;
                    margin-bottom: 30px;
                    text-align: center;
                    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                }}
                
                .header h1 {{
                    font-size: 2.5em;
                    margin-bottom: 10px;
                }}
                
                .header .subtitle {{
                    font-size: 1.2em;
                    opacity: 0.9;
                }}
                
                .section {{
                    background: white;
                    padding: 25px;
                    margin-bottom: 25px;
                    border-radius: 8px;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.05);
                }}
                
                .section h2 {{
                    color: var(--primary-color);
                    border-bottom: 2px solid var(--secondary-color);
                    padding-bottom: 10px;
                    margin-bottom: 20px;
                    font-size: 1.5em;
                }}
                
                table {{
                    width: 100%;
                    border-collapse: collapse;
                    margin-bottom: 20px;
                }}
                
                table th,
                table td {{
                    padding: 12px 15px;
                    text-align: left;
                    border-bottom: 1px solid var(--border-color);
                }}
                
                table th {{
                    background-color: var(--primary-color);
                    color: white;
                    font-weight: 600;
                }}
                
                table tr:hover {{
                    background-color: rgba(52, 152, 219, 0.05);
                }}
                
                .industry-section {{
                    margin-bottom: 30px;
                }}
                
                .industry-section h3 {{
                    color: var(--secondary-color);
                    margin-bottom: 15px;
                    font-size: 1.3em;
                }}
                
                .dragon-type {{
                    display: inline-block;
                    padding: 4px 8px;
                    border-radius: 4px;
                    font-size: 0.8em;
                    font-weight: bold;
                }}
                
                .dragon-type.空间 {{
                    background-color: var(--danger-color);
                    color: white;
                }}
                
                .dragon-type.日内 {{
                    background-color: var(--warning-color);
                    color: white;
                }}
                
                .dragon-type.中军 {{
                    background-color: var(--success-color);
                    color: white;
                }}
                
                .score-badge {{
                    display: inline-block;
                    padding: 2px 8px;
                    background: linear-gradient(45deg, #ff6b6b, #ee5a24);
                    color: white;
                    border-radius: 12px;
                    font-weight: bold;
                    font-size: 0.9em;
                }}
                
                .market-status {{
                    display: flex;
                    justify-content: space-between;
                    flex-wrap: wrap;
                    gap: 15px;
                }}
                
                .status-card {{
                    flex: 1;
                    min-width: 200px;
                    padding: 20px;
                    border-radius: 8px;
                    text-align: center;
                    color: white;
                }}
                
                .status-card.sentiment {{
                    background: linear-gradient(45deg, #3498db, #2980b9);
                }}
                
                .status-card.cycle {{
                    background: linear-gradient(45deg, #9b59b6, #8e44ad);
                }}
                
                .status-card.advice {{
                    background: linear-gradient(45deg, #27ae60, #229954);
                }}
                
                .recommendations-grid {{
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                    gap: 20px;
                    margin-top: 20px;
                }}
                
                .recommendation-card {{
                    background: white;
                    border: 1px solid var(--border-color);
                    border-radius: 8px;
                    overflow: hidden;
                    transition: transform 0.3s ease, box-shadow 0.3s ease;
                }}
                
                .recommendation-card:hover {{
                    transform: translateY(-5px);
                    box-shadow: 0 8px 25px rgba(0,0,0,0.1);
                }}
                
                .card-header {{
                    background: var(--primary-color);
                    color: white;
                    padding: 15px;
                    display: flex;
                    align-items: center;
                    justify-content: space-between;
                }}
                
                .card-header .rank {{
                    background: var(--secondary-color);
                    color: white;
                    padding: 5px 10px;
                    border-radius: 20px;
                    font-weight: bold;
                }}
                
                .card-body {{
                    padding: 15px;
                }}
                
                .card-body .score {{
                    font-size: 1.2em;
                    margin-bottom: 10px;
                    color: var(--primary-color);
                }}
                
                .card-body .metrics {{
                    display: flex;
                    justify-content: space-between;
                    margin-bottom: 10px;
                    font-size: 0.9em;
                }}
                
                .card-body .analysis {{
                    font-size: 0.8em;
                    color: #666;
                    background: var(--light-bg);
                    padding: 8px;
                    border-radius: 4px;
                }}
                
                .footer {{
                    text-align: center;
                    margin-top: 40px;
                    padding: 20px;
                    color: #666;
                    border-top: 1px solid var(--border-color);
                }}
                
                @media (max-width: 768px) {{
                    .market-status {{
                        flex-direction: column;
                    }}
                    
                    .recommendations-grid {{
                        grid-template-columns: 1fr;
                    }}
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🐉 龙头股分析详细报告</h1>
                    <div class="subtitle">生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
                </div>
                
                <div class="section">
                    <h2>📊 市场环境分析</h2>
                    <div class="market-status">
                        <div class="status-card sentiment">
                            <h3>市场情绪</h3>
                            <p>{market_sentiment}</p>
                        </div>
                        <div class="status-card cycle">
                            <h3>市场周期</h3>
                            <p>{market_cycle}</p>
                        </div>
                        <div class="status-card advice">
                            <h3>策略建议</h3>
                            <p>{strategy_advice}</p>
                        </div>
                    </div>
                </div>
                
                <div class="section">
                    <h2>🔥 热点板块分析</h2>
                    <table>
                        <thead>
                            <tr>
                                <th>排名</th>
                                <th>板块名称</th>
                                <th>涨跌幅</th>
                                <th>强度</th>
                                <th>上涨家数</th>
                            </tr>
                        </thead>
                        <tbody>
                            {industry_table}
                        </tbody>
                    </table>
                </div>
                
                <div class="section">
                    <h2>🐲 龙头股推荐</h2>
                    {dragon_stocks_table}
                </div>
                
                <div class="section">
                    <h2>🏆 综合推荐</h2>
                    <div class="recommendations-grid">
                        {top_recommendations}
                    </div>
                </div>
                
                <div class="section">
                    <h2>💡 投资建议</h2>
                    <div style="background: #e8f4fd; padding: 20px; border-radius: 8px; border-left: 4px solid var(--secondary-color);">
                        <h3 style="color: var(--primary-color); margin-bottom: 15px;">操作策略指南</h3>
                        <ul style="list-style-type: none; padding-left: 0;">
                            <li style="margin-bottom: 10px; padding-left: 20px; position: relative;">
                                <span style="position: absolute; left: 0; color: var(--success-color);">✓</span>
                                <strong>仓位管理：</strong>建议总仓位控制在60-80%，根据市场情绪动态调整
                            </li>
                            <li style="margin-bottom: 10px; padding-left: 20px; position: relative;">
                                <span style="position: absolute; left: 0; color: var(--success-color);">✓</span>
                                <strong>买入策略：</strong>优先选择得分高的龙头股，分批建仓，避免追高
                            </li>
                            <li style="margin-bottom: 10px; padding-left: 20px; position: relative;">
                                <span style="position: absolute; left: 0; color: var(--success-color);">✓</span>
                                <strong>风险控制：</strong>单只股票最大亏损不超过本金的2%，设置明确止损位
                            </li>
                            <li style="margin-bottom: 10px; padding-left: 20px; position: relative;">
                                <span style="position: absolute; left: 0; color: var(--success-color);">✓</span>
                                <strong>持有周期：</strong>空间龙3-5天，中军龙5-10天，根据市场变化灵活调整
                            </li>
                        </ul>
                    </div>
                </div>
                
                <div class="footer">
                    <p>📈 本报告基于量化分析生成，仅供参考，投资有风险，入市需谨慎</p>
                    <p>🔄 报告更新频率：每日收盘后 | 数据来源：akshare + tushare</p>
                </div>
            </div>
        </body>
        </html>
        """
        
        return html_template