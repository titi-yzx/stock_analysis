#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import logging
import warnings
from datetime import datetime, timedelta
import pandas as pd
import akshare as ak

# 禁用警告
warnings.filterwarnings('ignore')

# 设置环境变量禁用进度条
os.environ["AKSHARE_PROGRESS"] = "false"

# 导入自定义模块
from config.config_manager import ConfigManager
from data.data_fetcher import EnhancedDataFetcher
from data.database import StockDatabase
from analysis.technical_analyzer import AdvancedTechnicalAnalyzer
from analysis.fundamental_analyzer import FundamentalAnalyzer
from analysis.dragon_analyzer import AdvancedDragonAnalyzer
from analysis.market_analyzer import MarketCycleAnalyzer
from risk.risk_manager import RiskManagementSystem
from visualization.report_visualizer import ReportVisualizer

# 配置日志系统
def setup_logging(config):
    """配置日志系统"""
    log_level = getattr(logging, config.get('logging.level', 'INFO').upper())
    log_file = config.get('logging.file_path', 'stock_analysis.log')
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

# 辅助函数（保持不变）
def check_space_dragon(data):
    """检查是否空间龙（连板最多）"""
    limit_up_count = 0
    for i in range(1, min(6, len(data))):
        if is_limit_up(data.iloc[-i]):
            limit_up_count += 1
    return limit_up_count >= 2

def check_intraday_dragon(latest, prev):
    """检查是否日内龙（快速涨停）"""
    return (latest['收盘'] >= latest['开盘'] * 1.095 and
            latest['收盘'] == latest['最高'] and
            (latest['收盘'] - latest['最低']) / latest['最低'] < 0.03)

def check_steady_dragon(data):
    """检查是否趋势中军龙（市值大、走势稳）"""
    if len(data) < 20:
        return False
        
    returns = data['收盘'].pct_change().dropna()
    volatility = returns.std()
    
    ma5 = data['MA5'].iloc[-1]
    ma20 = data['MA20'].iloc[-1]
    ma60 = data['收盘'].rolling(60).mean().iloc[-1]
    
    return (volatility < 0.03 and 
            ma5 > ma20 > ma60 and 
            data['收盘'].iloc[-1] > ma5)

def calculate_score(data, is_space, is_intraday, is_steady, industry_strength, dragon_score=0.5):
    """计算综合得分"""
    latest = data.iloc[-1]
    score = 0
    
    if is_space:
        score += 30
    if is_intraday:
        score += 25
    if is_steady:
        score += 20
    
    volume_ratio = latest['成交量'] / latest['成交量_MA5'] if latest['成交量_MA5'] > 0 else 1
    if volume_ratio > 2:
        score += 15
    elif volume_ratio > 1.5:
        score += 10
    
    ma5 = latest['MA5'] if not pd.isna(latest['MA5']) else 0
    ma20 = latest['MA20'] if not pd.isna(latest['MA20']) else 0
    
    if ma5 > ma20 and latest['收盘'] > ma5:
        score += 15
    
    score += industry_strength * 0.5
    
    # 加入龙头分析得分
    score += dragon_score * 20
    
    return score

def is_limit_up(data_point):
    """判断是否涨停"""
    code = data_point['代码']
    if code.startswith('68') or code.startswith('30'):
        threshold = 1.20
    elif code.startswith('8') or code.startswith('4'):
        threshold = 1.30
    else:
        threshold = 1.10
        
    return data_point['收盘'] >= data_point['开盘'] * threshold

def get_stock_name(stock_code):
    """获取股票名称"""
    for attempt in range(3):
        try:
            stock_info = ak.stock_individual_info_em(symbol=stock_code)
            if stock_info is not None and len(stock_info) > 0:
                return stock_info.iloc[0]['value']
            return stock_code
        except Exception as e:
            if attempt == 2:
                logging.warning(f"获取股票{stock_code}名称失败: {e}")
                return stock_code
            time.sleep(1)

def get_dragon_type(is_space, is_intraday, is_steady):
    """获取龙头类型"""
    if is_space:
        return "空间龙"
    elif is_intraday:
        return "日内龙"
    elif is_steady:
        return "中军龙"
    return "其他"

def screen_dragon_heads(data_fetcher, industry_stocks, industry_strength, dragon_analyzer, market_data, industry_data):
    """筛选龙头候选股"""
    results = []
    
    for stock_code in industry_stocks:
        # 验证股票代码
        valid_code = data_fetcher.validate_and_format_stock_code(stock_code)
        if valid_code is None:
            continue
            
        stock_data = data_fetcher.get_stock_data(
            valid_code, 
            start_date=(datetime.now() - timedelta(days=60)).strftime("%Y%m%d")
        )
        if stock_data is None or len(stock_data) < 20:
            continue
        
        # 检查必要的列是否存在
        necessary_columns = ['收盘', '开盘', '最高', '最低', '成交量']
        missing_columns = [col for col in necessary_columns if col not in stock_data.columns]
        
        if missing_columns:
            logging.warning(f"股票{valid_code}缺少必要的列: {missing_columns}")
            continue
        
        # 使用高级龙头识别分析
        dragon_analysis = dragon_analyzer.identify_true_dragon(stock_data, industry_data, market_data)
        if dragon_analysis is None:
            continue
        
        # 计算技术指标
        stock_data['MA5'] = stock_data['收盘'].rolling(5).mean()
        stock_data['MA10'] = stock_data['收盘'].rolling(10).mean()
        stock_data['MA20'] = stock_data['收盘'].rolling(20).mean()
        stock_data['成交量_MA5'] = stock_data['成交量'].rolling(5).mean()
        
        latest = stock_data.iloc[-1]
        prev = stock_data.iloc[-2]
        
        # 判断龙头特征
        is_space_dragon = check_space_dragon(stock_data)
        is_intraday_dragon = check_intraday_dragon(latest, prev)
        is_steady_dragon = check_steady_dragon(stock_data)
        
        # 计算综合得分
        score = calculate_score(
            stock_data, is_space_dragon, is_intraday_dragon, 
            is_steady_dragon, industry_strength, dragon_analysis['composite_score']
        )
        
        if score > 0:
            stock_name = get_stock_name(valid_code)
            dragon_type = get_dragon_type(is_space_dragon, is_intraday_dragon, is_steady_dragon)
            
            logging.info(f"发现候选龙头股: {valid_code} {stock_name} ({dragon_type}), 得分: {score:.1f}")
            
            results.append({
                '代码': valid_code,
                '名称': stock_name,
                '类型': dragon_type,
                '最新价': latest['收盘'],
                '涨跌幅': (latest['收盘'] - prev['收盘']) / prev['收盘'] * 100,
                '成交量比': latest['成交量'] / latest['成交量_MA5'] if latest['成交量_MA5'] > 0 else 0,
                '得分': score,
                '龙头分析': dragon_analysis
            })
                
    return pd.DataFrame(results)

def identify_hot_industries(industry_df, config):
    """识别热点板块"""
    if industry_df is None:
        return None
        
    # 确保所需的列存在
    required_columns = ['涨跌幅', '换手率', '上涨家数']
    for col in required_columns:
        if col not in industry_df.columns:
            logging.error(f"行业数据缺少必要列: {col}")
            return None
    
    # 计算板块强度指标
    weights = config.get('analysis.industry_strength_weights', {})
    industry_df['强度'] = (industry_df['涨跌幅'] * weights.get('涨跌幅', 0.5) + 
                          industry_df['换手率'] * weights.get('换手率', 0.3) + 
                          industry_df['上涨家数'] * weights.get('上涨家数', 0.2))
    
    # 按强度排序
    hot_industries = industry_df.sort_values('强度', ascending=False).head(
        config.get('analysis.hot_industries_count', 5)
    )
    
    logging.info(f"识别到热点板块: {[row['板块名称'] for _, row in hot_industries.iterrows()]}")
    return hot_industries

def generate_daily_report(hot_industries, industry_dragon_heads, db_manager, 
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
        logging.warning("今日未发现符合条件的龙头股")
    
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

def generate_investment_advice(industry_dragon_heads, risk_manager, market_sentiment):
    """生成具体的投资建议"""
    advice = "\n【具体投资建议】\n"
    
    # 计算总推荐仓位
    total_recommended_position = 0
    portfolio_value = 100000  # 假设10万元本金
    
    for industry_name, dragon_heads in industry_dragon_heads.items():
        if len(dragon_heads) > 0:
            top_stock = dragon_heads.iloc[0]  # 取每个行业得分最高的股票
            
            # 计算建议仓位
            position_size = risk_manager.calculate_position_size(
                top_stock['得分'], 0, portfolio_value
            )
            position_percent = (position_size / portfolio_value) * 100
            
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

def run_enhanced_stock_analysis():
    """运行增强版选股分析"""
    # 初始化配置
    config = ConfigManager.get_instance()
    
    # 设置日志
    logger = setup_logging(config)
    
    logger.info("="*50)
    logger.info("开始增强版龙头股分析...")
    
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
        risk_manager = RiskManagementSystem(config)
        report_visualizer = ReportVisualizer(config, db_manager)
        
        # 获取市场数据
        logger.info("获取市场数据...")
        market_data = data_fetcher.get_market_data()
        
        # 分析市场周期和情绪
        market_sentiment = market_analyzer.analyze_market_sentiment(market_data)
        market_cycle = market_analyzer.determine_market_cycle(market_data)
        strategy_advice = market_analyzer.get_recommended_strategy(market_cycle, market_sentiment)
        
        logger.info(f"市场情绪: {market_sentiment}, 市场周期: {market_cycle}")
        logger.info(f"策略建议: {strategy_advice}")
        
        # 步骤1: 识别最强热点板块
        logger.info("步骤1: 识别最强热点板块...")
        industry_df = data_fetcher.get_industry_data()
        if industry_df is None:
            logger.error("获取热点板块失败，程序退出")
            return
        
        hot_industries = identify_hot_industries(industry_df, config)
        if hot_industries is None:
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
            if industry_stocks is None:
                logger.warning(f"无法获取板块'{industry_name}'的成分股，跳过")
                continue
            
            # 筛选该板块的龙头股
            dragon_heads = screen_dragon_heads(
                data_fetcher, industry_stocks, industry_strength, 
                dragon_analyzer, market_data, industry_df
            )
            industry_dragon_heads[industry_name] = dragon_heads
            
            logger.info(f"  找到 {len(dragon_heads)} 只候选龙头股")
        
        # 步骤3: 生成报告
        logger.info("步骤3: 生成分析报告...")
        report = generate_daily_report(
            hot_industries, industry_dragon_heads, db_manager,
            market_sentiment, market_cycle, strategy_advice
        )
        
        # 步骤4: 生成投资建议
        logger.info("步骤4: 生成投资建议...")
        investment_advice = generate_investment_advice(
            industry_dragon_heads, risk_manager, market_sentiment
        )
        report += "\n" + investment_advice
        
        # 步骤5: 可视化分析
        logger.info("步骤5: 生成可视化报告...")
        
        # 获取追踪数据进行可视化
        tracking_data = db_manager.get_tracking_data(config.get('analysis.tracking_days', 30))
        
        if tracking_data is not None and not tracking_data.empty:
            report_visualizer.create_performance_dashboard(tracking_data)
        else:
            logger.warning("没有足够的追踪数据生成可视化报告")
        
        # 保存报告到文件
        output_dir = config.get('report.output_directory', 'reports')
        os.makedirs(output_dir, exist_ok=True)
        filename = f"{output_dir}/龙头股分析报告_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        with open(filename, "w", encoding="utf-8") as f:
            f.write(report)
        
        logger.info(f"分析完成! 报告已保存到文件: {filename}")
        print(report)  # 在控制台打印报告
        
    except Exception as e:
        logger.error(f"选股过程中发生未预期的错误: {e}")
        import traceback
        traceback.print_exc()
    
    logger.info("龙头股分析任务完成!")
    logger.info("="*50)

# 运行增强版分析
if __name__ == "__main__":
    run_enhanced_stock_analysis()